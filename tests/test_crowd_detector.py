"""Unit and integration tests for CrowdDetector and run_crowd_on_video.py."""
from __future__ import annotations

import csv
import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

from threat_detection.detectors.crowd import CrowdDetector
from threat_detection.types import DetectorOutput, Segment

EXPECTED_META_KEYS = {
    "speed",
    "speed_rise",
    "divergence",
    "direction_entropy",
    "moving_fraction",
    "valid_pairs",
    "warmed_up",
    "baseline_mean",
    "baseline_std",
    "contributions",
}


def _make_textured_bgr(seed: int = 0, height: int = 120, width: int = 160) -> np.ndarray:
    rng = np.random.default_rng(seed)
    gray = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    gray = cv2.GaussianBlur(gray, (5, 5), 1.5)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def _zoom_bgr(frame_bgr: np.ndarray, scale: float) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 0.0, scale)
    return cv2.warpAffine(frame_bgr, mat, (w, h), borderMode=cv2.BORDER_REFLECT)


def _shift_bgr(frame_bgr: np.ndarray, dx: float, dy: float = 0.0) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    mat = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame_bgr, mat, (w, h), borderMode=cv2.BORDER_REFLECT)


def _assert_valid_output(out: DetectorOutput) -> None:
    assert isinstance(out, DetectorOutput)
    assert out.name == "crowd"
    assert 0.0 <= out.score <= 1.0
    assert 0.0 <= out.confidence <= 1.0
    assert math.isfinite(out.score)
    assert math.isfinite(out.confidence)
    assert EXPECTED_META_KEYS.issubset(out.meta.keys())
    for key in ("speed", "speed_rise", "divergence", "direction_entropy", "moving_fraction", "baseline_mean", "baseline_std"):
        assert math.isfinite(float(out.meta[key]))


def test_static_segments_yield_low_score_after_warmup():
    detector = CrowdDetector()
    frame = _make_textured_bgr(seed=10)
    seg = Segment(frames=[frame.copy() for _ in range(4)], timestamps=[0.0, 0.5, 1.0, 1.5])

    outputs = [detector.predict(seg) for _ in range(6)]
    for out in outputs:
        _assert_valid_output(out)

    final_out = outputs[-1]
    assert final_out.meta["warmed_up"] is True
    assert final_out.score < 0.3


def test_outward_zoom_gives_high_score_and_positive_divergence():
    detector = CrowdDetector()
    base = _make_textured_bgr(seed=21, height=160, width=200)
    static_seg = Segment(frames=[base.copy() for _ in range(4)], timestamps=[0.0, 0.5, 1.0, 1.5])

    for _ in range(5):
        out = detector.predict(static_seg)
        _assert_valid_output(out)
    calm_score = out.score

    zoom_frames = [_zoom_bgr(base, 1.0 + 0.08 * i) for i in range(4)]
    zoom_seg = Segment(frames=zoom_frames, timestamps=[10.0, 10.5, 11.0, 11.5])
    zoom_out = detector.predict(zoom_seg)
    _assert_valid_output(zoom_out)

    assert zoom_out.meta["divergence"] > 0.0
    assert zoom_out.score > calm_score + 0.3
    assert zoom_out.score > 0.5


def test_random_patch_directions_have_higher_entropy_than_uniform_motion():
    base = _make_textured_bgr(seed=33, height=160, width=160)

    # Uniform translation to the right
    det_uniform = CrowdDetector()
    uniform_frames = [_shift_bgr(base, dx=6.0 * i) for i in range(4)]
    uniform_out = det_uniform.predict(Segment(frames=uniform_frames, timestamps=[0.0, 0.5, 1.0, 1.5]))
    _assert_valid_output(uniform_out)

    # Four quadrants moving in four orthogonal directions
    det_chaotic = CrowdDetector()
    f0 = base.copy()
    f1 = base.copy()
    h, w = base.shape[:2]
    mh, mw = h // 2, w // 2
    f1[:mh, :mw] = _shift_bgr(base[:mh, :mw], dx=6.0, dy=0.0)
    f1[:mh, mw:] = _shift_bgr(base[:mh, mw:], dx=-6.0, dy=0.0)
    f1[mh:, :mw] = _shift_bgr(base[mh:, :mw], dx=0.0, dy=6.0)
    f1[mh:, mw:] = _shift_bgr(base[mh:, mw:], dx=0.0, dy=-6.0)

    chaotic_out = det_chaotic.predict(Segment(frames=[f0, f1], timestamps=[0.0, 0.5]))
    _assert_valid_output(chaotic_out)

    assert chaotic_out.meta["direction_entropy"] > uniform_out.meta["direction_entropy"] + 0.2


def test_confidence_lower_before_warmup_and_on_degraded_segments():
    detector = CrowdDetector()
    base = _make_textured_bgr(seed=44)
    moving_frames = [_shift_bgr(base, dx=2.0 * i) for i in range(4)]
    seg = Segment(frames=moving_frames, timestamps=[0.0, 0.5, 1.0, 1.5])

    first_out = detector.predict(seg)
    _assert_valid_output(first_out)
    assert first_out.meta["warmed_up"] is False

    # Warm up on low-score segments
    for _ in range(4):
        detector.predict(seg)

    warmed_out = detector.predict(seg)
    _assert_valid_output(warmed_out)
    assert warmed_out.meta["warmed_up"] is True
    assert first_out.confidence < warmed_out.confidence

    # Degraded segment with a None frame has lower confidence than full segment
    degraded_seg = Segment(frames=[moving_frames[0], None, moving_frames[2], moving_frames[3]], timestamps=[0.0, 0.5, 1.0, 1.5])
    degraded_out = detector.predict(degraded_seg)
    _assert_valid_output(degraded_out)
    assert degraded_out.confidence < warmed_out.confidence


def test_high_score_segment_does_not_update_baseline_and_reset_clears_it():
    detector = CrowdDetector()
    base = _make_textured_bgr(seed=55, height=160, width=200)
    static_seg = Segment(frames=[base.copy() for _ in range(4)], timestamps=[0.0, 0.5, 1.0, 1.5])

    for _ in range(5):
        detector.predict(static_seg)
    baseline_before = detector.predict(static_seg).meta["baseline_mean"]

    # High-score outward expansion segment should NOT inflate baseline_mean
    zoom_frames = [_zoom_bgr(base, 1.0 + 0.1 * i) for i in range(4)]
    panic_out = detector.predict(Segment(frames=zoom_frames, timestamps=[10.0, 10.5, 11.0, 11.5]))
    assert panic_out.score >= float(detector.config["baseline_update_max_score"])

    after_panic_out = detector.predict(static_seg)
    assert after_panic_out.meta["baseline_mean"] == baseline_before

    detector.reset()
    reset_out = detector.predict(static_seg)
    assert reset_out.meta["warmed_up"] is False
    assert reset_out.meta["baseline_mean"] == 0.0


def test_edge_cases_return_valid_outputs_without_exceptions():
    detector = CrowdDetector()
    frame_a = _make_textured_bgr(seed=66, height=120, width=160)
    frame_b = _make_textured_bgr(seed=67, height=80, width=100)
    black = np.zeros((120, 160, 3), dtype=np.uint8)

    edge_segments = [
        Segment(frames=[], timestamps=[]),
        Segment(frames=[frame_a], timestamps=[0.0]),
        Segment(frames=[black, black, black], timestamps=[0.0, 0.5, 1.0]),
        Segment(frames=[frame_a, None, frame_a], timestamps=[0.0, 0.5, 1.0]),
        Segment(frames=[frame_a, frame_b], timestamps=[0.0, 0.5]),
        Segment(frames=[frame_a, frame_a, frame_a], timestamps=[1.0, 1.0, 0.5]),
    ]

    for seg in edge_segments:
        out = detector.predict(seg)
        _assert_valid_output(out)


def test_run_crowd_on_video_smoke(tmp_path: Path):
    video_path = tmp_path / "crowd_smoke.avi"
    out_csv = tmp_path / "outputs" / "crowd_smoke.csv"
    out_png = tmp_path / "outputs" / "crowd_smoke.png"

    fps = 10.0
    width, height = 160, 120
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    assert writer.isOpened()

    base = _make_textured_bgr(seed=99, height=height, width=width)
    try:
        # 60 frames = 6 seconds -> at 0.5s sampling, 12 frames = 2 full 6-frame segments
        for idx in range(60):
            frame = base if idx < 30 else _zoom_bgr(base, 1.0 + 0.02 * (idx - 29))
            writer.write(frame)
    finally:
        writer.release()

    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "run_crowd_on_video.py"),
            "--video",
            str(video_path),
            "--config",
            str(repo_root / "configs" / "default.yaml"),
            "--out-csv",
            str(out_csv),
            "--out-png",
            str(out_png),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_csv.exists()
    assert out_png.exists() and out_png.stat().st_size > 0

    with out_csv.open("r", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    for row in rows:
        assert 0.0 <= float(row["score"]) <= 1.0
        assert 0.0 <= float(row["confidence"]) <= 1.0
        assert "divergence" in row and "direction_entropy" in row
