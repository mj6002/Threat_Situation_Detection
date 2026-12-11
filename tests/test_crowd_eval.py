"""Unit and end-to-end smoke tests for crowd evaluation, labelling, and tuning."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import yaml

from threat_detection.detectors.crowd import CrowdDetector, compute_crowd_score, load_crowd_config
from threat_detection.detectors.crowd_eval_utils import (
    check_segment_label_counts,
    compute_classification_metrics,
    compute_clip_latencies,
    evaluate_predictions,
    iter_sliding_segments,
    label_segment_interval,
    leave_one_scene_out_splits,
    rescore_rows_with_config,
)
from threat_detection.io.video import iter_segments
from threat_detection.types import Segment


def test_label_segment_interval_overlap_and_edges():
    # Segment [10, 12] (dur=2), abnormal [11, None] -> overlap=1.0 (50%) -> label 1
    assert label_segment_interval(10.0, 12.0, 11.0, None, min_overlap=0.5) == 1
    # Segment [10, 12], abnormal [11.2, None] -> overlap=0.8 (40%) -> label 0
    assert label_segment_interval(10.0, 12.0, 11.2, None, min_overlap=0.5) == 0
    # Bounded interval [5, 8]: segment [7, 10] has overlap 1.0/3.0 < 0.5 -> label 0
    assert label_segment_interval(7.0, 10.0, 5.0, 8.0, min_overlap=0.5) == 0
    # Bounded interval [5, 8]: segment [6, 9] has overlap 2.0/3.0 >= 0.5 -> label 1
    assert label_segment_interval(6.0, 9.0, 5.0, 8.0, min_overlap=0.5) == 1
    # Purely normal clip (abnormal_start_s is None)
    assert label_segment_interval(0.0, 3.0, None, None, min_overlap=0.5) == 0
    # Zero-duration edge segment inside vs outside
    assert label_segment_interval(5.0, 5.0, 5.0, 8.0, min_overlap=0.5) == 1
    assert label_segment_interval(4.9, 4.9, 5.0, 8.0, min_overlap=0.5) == 0


def test_classification_metrics_and_low_conf_modes_match_hand_calculation():
    # Hand-made table of 4 rows
    # Row 0: y=0, score=0.2, conf=0.8 -> pred=0 (TN)
    # Row 1: y=0, score=0.8, conf=0.9 -> pred=1 (FP)
    # Row 2: y=1, score=0.7, conf=0.1 -> low conf! (FN in no-alert mode; excluded in exclude mode)
    # Row 3: y=1, score=0.9, conf=0.9 -> pred=1 (TP)
    rows = [
        {"clip_path": "c1", "scene_id": "s1", "start": 0.0, "end": 2.5, "label": 0, "score": 0.2, "confidence": 0.8},
        {"clip_path": "c1", "scene_id": "s1", "start": 3.0, "end": 5.5, "label": 0, "score": 0.8, "confidence": 0.9},
        {"clip_path": "c1", "scene_id": "s1", "start": 6.0, "end": 8.5, "label": 1, "score": 0.7, "confidence": 0.1},
        {"clip_path": "c1", "scene_id": "s1", "start": 9.0, "end": 11.5, "label": 1, "score": 0.9, "confidence": 0.9},
    ]
    events = {"c1": {"clip_path": "c1", "scene_id": "s1", "abnormal_start_s": 6.0, "abnormal_end_s": None}}

    # Direct check of compute_classification_metrics on [0,0,1,1] vs [0,1,0,1]
    cm_direct = compute_classification_metrics([0, 0, 1, 1], [0, 1, 0, 1])
    assert cm_direct["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert cm_direct["abnormal"]["precision"] == pytest.approx(0.5)
    assert cm_direct["abnormal"]["recall"] == pytest.approx(0.5)
    assert cm_direct["abnormal"]["f1"] == pytest.approx(0.5)

    res = evaluate_predictions(rows, events, threshold=0.5, min_confidence=0.3, alerts_cfg=None)
    # Low-conf as no alert -> TN=1, FP=1, FN=1, TP=1
    assert res["low_conf_as_no_alert"]["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    # Exclude low-conf -> row 2 excluded (count=1), remaining [0,0,1] vs [0,1,1] -> TN=1, FP=1, FN=0, TP=1
    assert res["exclude_low_conf"]["excluded_count"] == 1
    assert res["exclude_low_conf"]["confusion_matrix"] == {"tn": 1, "fp": 1, "fn": 0, "tp": 1}
    assert res["exclude_low_conf"]["abnormal"]["recall"] == pytest.approx(1.0)
    assert res["exclude_low_conf"]["abnormal"]["precision"] == pytest.approx(0.5)
    # 1 false alarm at t=5.5 (outside [6.0, 11.5]) over 11.5s => 1 / (11.5/3600)
    assert res["false_alarms_per_hour"] == pytest.approx(3600.0 / 11.5)


def test_latency_detected_and_miss():
    rows = [
        # Clip 1: abnormal starts at 5.0; score crosses 0.5 at seg ending 7.0 (lat=2.0s),
        # and PersistenceAlerter (min_consecutive=2, threshold=0.6) fires at seg ending 9.5 (lat=4.5s)
        {"clip_path": "c1", "start": 0.0, "end": 2.5, "score": 0.1},
        {"clip_path": "c1", "start": 3.0, "end": 5.0, "score": 0.2},
        {"clip_path": "c1", "start": 5.5, "end": 7.0, "score": 0.7},
        {"clip_path": "c1", "start": 7.5, "end": 9.5, "score": 0.8},
        # Clip 2: abnormal starts at 4.0; never crosses threshold -> miss
        {"clip_path": "c2", "start": 0.0, "end": 2.5, "score": 0.1},
        {"clip_path": "c2", "start": 3.0, "end": 5.5, "score": 0.2},
        {"clip_path": "c2", "start": 6.0, "end": 8.5, "score": 0.3},
    ]
    events = {
        "c1": {"clip_path": "c1", "abnormal_start_s": 5.0, "abnormal_end_s": None},
        "c2": {"clip_path": "c2", "abnormal_start_s": 4.0, "abnormal_end_s": None},
    }
    alerts_cfg = {"threshold": 0.6, "min_consecutive": 2, "cooldown_seconds": 30}
    lat = compute_clip_latencies(rows, events, score_threshold=0.5, alerts_cfg=alerts_cfg)

    assert lat["total_events"] == 2
    assert lat["segment_misses"] == 1
    assert lat["segment_mean_latency_s"] == pytest.approx(2.0)
    assert lat["alert_misses"] == 1
    assert lat["alert_mean_latency_s"] == pytest.approx(4.5)


def test_leave_one_scene_out_splitter_isolates_held_out_scene():
    rows = [
        {"scene_id": "scene_1", "id": 1},
        {"scene_id": "scene_2", "id": 2},
        {"scene_id": "scene_3", "id": 3},
        {"scene_id": "scene_2", "id": 4},
    ]
    splits = leave_one_scene_out_splits(rows)
    assert [s[0] for s in splits] == ["scene_1", "scene_2", "scene_3"]
    for held_out, tune_rows, test_rows in splits:
        assert all(r["scene_id"] != held_out for r in tune_rows)
        assert all(r["scene_id"] == held_out for r in test_rows)
        assert len(tune_rows) + len(test_rows) == len(rows)


def test_shared_score_function_matches_crowd_detector_exactly():
    cfg = load_crowd_config()
    det = CrowdDetector(cfg)
    rng = np.random.default_rng(7)
    gray = cv2.GaussianBlur(rng.integers(0, 256, size=(120, 160), dtype=np.uint8), (5, 5), 1.5)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    cached_rows = []
    det_scores = []
    for seg_idx in range(5):
        shift = 0.0 if seg_idx < 3 else 10.0
        frames = [
            cv2.warpAffine(base, np.float32([[1, 0, shift * i], [0, 1, 0]]), (160, 120), borderMode=cv2.BORDER_REFLECT)
            for i in range(4)
        ]
        out = det.predict(Segment(frames=frames, timestamps=[0.0, 0.5, 1.0, 1.5]))
        det_scores.append(out.score)

        # Direct single-segment formula check
        direct_score, _ = compute_crowd_score(
            speed=out.meta["speed"],
            speed_rise=out.meta["speed_rise"],
            divergence=out.meta["divergence"],
            direction_entropy=out.meta["direction_entropy"],
            config=cfg,
        )
        assert out.score == pytest.approx(direct_score, abs=1e-12)

        cached_rows.append(
            {
                "clip_path": "clip_a",
                "seg_idx": seg_idx,
                "valid_pairs": out.meta["valid_pairs"],
                "speed": out.meta["speed"],
                "divergence": out.meta["divergence"],
                "direction_entropy": out.meta["direction_entropy"],
            }
        )

    recomputed = rescore_rows_with_config(cached_rows, cfg)
    assert recomputed == pytest.approx(det_scores, abs=1e-12)


def _write_synthetic_clip(path: Path, seed: int, fps: float = 10.0, total_frames: int = 80) -> None:
    width, height = 160, 120
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    assert writer.isOpened()
    rng = np.random.default_rng(seed)
    gray = cv2.GaussianBlur(rng.integers(0, 256, size=(height, width), dtype=np.uint8), (5, 5), 1.5)
    base = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    try:
        for idx in range(total_frames):
            if idx < 40:
                frame = base
            else:
                mat = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), 0.0, 1.0 + 0.03 * (idx - 39))
                frame = cv2.warpAffine(base, mat, (width, height), borderMode=cv2.BORDER_REFLECT)
            writer.write(frame)
    finally:
        writer.release()


def test_end_to_end_smoke_label_score_eval_tune_dump(tmp_path: Path):
    clip1 = tmp_path / "scene1.avi"
    clip2 = tmp_path / "scene2.avi"
    _write_synthetic_clip(clip1, seed=1)
    _write_synthetic_clip(clip2, seed=2)

    events_csv = tmp_path / "events.csv"
    events_csv.write_text(
        "clip_path,scene_id,abnormal_start_s,abnormal_end_s\n"
        f"{clip1},scene_1,4.0,\n"
        f"{clip2},scene_2,4.0,\n",
        encoding="utf-8",
    )

    repo_root = Path(__file__).resolve().parents[1]
    cfg_path = repo_root / "configs" / "default.yaml"
    labels_csv = tmp_path / "segments.csv"
    scores_csv = tmp_path / "scores.csv"
    eval_json = tmp_path / "eval.json"
    tune_yaml = tmp_path / "tune.yaml"
    fail_dir = tmp_path / "failures"

    for cmd in (
        [
            sys.executable,
            str(repo_root / "scripts" / "make_segment_labels.py"),
            "--events",
            str(events_csv),
            "--config",
            str(cfg_path),
            "--out",
            str(labels_csv),
        ],
        [
            sys.executable,
            str(repo_root / "scripts" / "score_crowd_dataset.py"),
            "--events",
            str(events_csv),
            "--config",
            str(cfg_path),
            "--out",
            str(scores_csv),
        ],
        [
            sys.executable,
            str(repo_root / "scripts" / "eval_crowd.py"),
            "--scores",
            str(scores_csv),
            "--labels",
            str(labels_csv),
            "--events",
            str(events_csv),
            "--config",
            str(cfg_path),
            "--out-json",
            str(eval_json),
        ],
        [
            sys.executable,
            str(repo_root / "scripts" / "tune_crowd.py"),
            "--scores",
            str(scores_csv),
            "--labels",
            str(labels_csv),
            "--events",
            str(events_csv),
            "--config",
            str(cfg_path),
            "--out-yaml",
            str(tune_yaml),
        ],
        [
            sys.executable,
            str(repo_root / "scripts" / "dump_crowd_failures.py"),
            "--scores",
            str(scores_csv),
            "--labels",
            str(labels_csv),
            "--config",
            str(cfg_path),
            "--k",
            "2",
            "--out-dir",
            str(fail_dir),
        ],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Failed {cmd[1]}: {proc.stderr}"

    report = json.loads(eval_json.read_text(encoding="utf-8"))
    assert report["num_folds"] == 2
    assert "mean_test_metrics" in report

    suggestion = yaml.safe_load(tune_yaml.read_text(encoding="utf-8"))
    assert suggestion["grid_combinations"] == 144
    assert "suggested_crowd" in suggestion
    assert fail_dir.exists()


def test_make_segment_labels_refuses_missing_onset(tmp_path: Path):
    clip1 = tmp_path / "scene1.avi"
    _write_synthetic_clip(clip1, seed=3, total_frames=20)
    events_csv = tmp_path / "events_missing.csv"
    events_csv.write_text(
        f"clip_path,scene_id,abnormal_start_s,abnormal_end_s\n{clip1},scene_1,,\n",
        encoding="utf-8",
    )

    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "make_segment_labels.py"),
            "--events",
            str(events_csv),
            "--config",
            str(repo_root / "configs" / "default.yaml"),
            "--out",
            str(tmp_path / "segments.csv"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode != 0
    assert "missing abnormal_start_s" in proc.stderr.lower()


def test_scrub_video_all_and_multipages(tmp_path: Path):
    clip1 = tmp_path / "umn_s1_q01.avi"
    clip2 = tmp_path / "umn_s2_q02.avi"
    _write_synthetic_clip(clip1, seed=4, fps=10.0, total_frames=40)  # 8 thumbs at 0.5s
    _write_synthetic_clip(clip2, seed=5, fps=10.0, total_frames=25)  # 5 thumbs at 0.5s

    events_csv = tmp_path / "events.csv"
    events_csv.write_text(
        "clip_path,scene_id,abnormal_start_s,abnormal_end_s\n"
        f"{clip1},scene_1,,\n"
        f"{clip2},scene_2,,\n",
        encoding="utf-8",
    )

    repo_root = Path(__file__).resolve().parents[1]
    scrub_dir = tmp_path / "scrub"
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "scrub_video.py"),
            "--all",
            "--events",
            str(events_csv),
            "--step-seconds",
            "0.5",
            "--max-per-sheet",
            "5",
            "--out-dir",
            str(scrub_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    # clip1 has 8 thumbs -> 2 pages (_part01, _part02); clip2 has 5 thumbs -> 1 page
    assert (scrub_dir / "umn_s1_q01_part01.png").exists()
    assert (scrub_dir / "umn_s1_q01_part02.png").exists()
    assert (scrub_dir / "umn_s2_q02.png").exists()


def test_sliding_segments_first_matches_iter_segments_exactly(tmp_path: Path):
    clip = tmp_path / "sliding.avi"
    _write_synthetic_clip(clip, seed=8, fps=10.0, total_frames=60)

    base_segs = list(iter_segments(str(clip), every_seconds=0.5, frames_per_segment=6))
    slide_segs = list(iter_sliding_segments(str(clip), every_seconds=0.5, frames_per_segment=6, hop_seconds=0.5))

    assert len(base_segs) >= 1 and len(slide_segs) > len(base_segs)
    assert slide_segs[0].timestamps == base_segs[0].timestamps
    for f_slide, f_base in zip(slide_segs[0].frames, base_segs[0].frames):
        assert np.array_equal(f_slide, f_base)

    # hop=0 reproduces non-overlapping iter_segments completely
    zero_hop = list(iter_sliding_segments(str(clip), every_seconds=0.5, frames_per_segment=6, hop_seconds=0.0))
    assert [s.timestamps for s in zero_hop] == [s.timestamps for s in base_segs]


def test_sliding_segments_hop_intervals(tmp_path: Path):
    clip = tmp_path / "hops.avi"
    _write_synthetic_clip(clip, seed=9, fps=10.0, total_frames=60)  # 6.0s -> 12 sampled frames at 0.5s

    segs_05 = list(iter_sliding_segments(str(clip), every_seconds=0.5, frames_per_segment=6, hop_seconds=0.5))
    starts_05 = [s.start for s in segs_05]
    assert starts_05 == pytest.approx([0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])

    segs_10 = list(iter_sliding_segments(str(clip), every_seconds=0.5, frames_per_segment=6, hop_seconds=1.0))
    starts_10 = [s.start for s in segs_10]
    assert starts_10 == pytest.approx([0.0, 1.0, 2.0, 3.0])


def test_check_segment_label_counts_exception_list():
    rows = [
        {"clip_path": "a.avi", "label": 0},
        {"clip_path": "a.avi", "label": 1},
        {"clip_path": "a.avi", "label": 1},
        {"clip_path": "a.avi", "label": 1},
        {"clip_path": "q11.avi", "label": 0},
        {"clip_path": "q11.avi", "label": 1},
    ]
    with pytest.raises(ValueError, match="q11.avi"):
        check_segment_label_counts(rows, min_abnormal=3, truncated_clips=())

    summary, warnings = check_segment_label_counts(rows, min_abnormal=3, truncated_clips=["q11.avi"])
    assert len(summary) == 2
    assert len(warnings) == 1 and "q11.avi" in warnings[0]

