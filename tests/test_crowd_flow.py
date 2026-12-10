"""Unit tests for crowd optical-flow helpers and config loading."""
from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

from threat_detection.detectors.crowd import (
    dense_flow,
    flow_magnitude_stats,
    load_crowd_config,
    to_gray_small,
)

REQUIRED_CROWD_KEYS = {
    "max_width",
    "min_speed_px_s",
    "pyr_scale",
    "levels",
    "winsize",
    "iterations",
    "poly_n",
    "poly_sigma",
}


def test_crowd_config_loads_with_required_keys():
    cfg = load_crowd_config()
    assert REQUIRED_CROWD_KEYS.issubset(cfg.keys())
    assert cfg["max_width"] > 0
    assert cfg["min_speed_px_s"] >= 0


def test_to_gray_small_respects_max_width_and_aspect_ratio():
    frame = np.zeros((240, 640, 3), dtype=np.uint8)
    small = to_gray_small(frame, max_width=320)
    assert small.ndim == 2
    assert small.shape == (120, 320)

    # Narrower frame should not be upscaled
    narrow = np.zeros((100, 160, 3), dtype=np.uint8)
    kept = to_gray_small(narrow, max_width=320)
    assert kept.shape == (100, 160)


def test_identical_frames_give_zero_speed_and_fraction():
    cfg = load_crowd_config()
    rng = np.random.default_rng(42)
    tex = rng.integers(0, 256, size=(120, 160), dtype=np.uint8)
    tex = cv2.GaussianBlur(tex, (5, 5), 1.5)

    flow = dense_flow(tex, tex, cfg)
    assert flow.shape == (120, 160, 2)
    speed, frac = flow_magnitude_stats(flow, min_speed_px_s=float(cfg["min_speed_px_s"]), dt=0.5)
    assert speed == pytest.approx(0.0, abs=1e-6)
    assert frac == pytest.approx(0.0, abs=1e-6)


def test_shifted_textured_frame_recovers_horizontal_shift():
    cfg = load_crowd_config()
    rng = np.random.default_rng(7)
    base = rng.integers(0, 256, size=(140, 180), dtype=np.uint8)
    prev = cv2.GaussianBlur(base, (5, 5), 1.5)

    shift_x = 4
    mat = np.float32([[1, 0, shift_x], [0, 1, 0]])
    curr = cv2.warpAffine(prev, mat, (180, 140), borderMode=cv2.BORDER_REFLECT)

    flow = dense_flow(prev, curr, cfg)
    # Inspect interior to avoid border warp effects
    interior = flow[20:-20, 20:-20]
    mean_dx = float(np.mean(interior[..., 0]))
    assert abs(mean_dx - shift_x) < 1.0

    speed, frac = flow_magnitude_stats(flow, min_speed_px_s=float(cfg["min_speed_px_s"]), dt=0.5)
    assert speed > 0.0
    assert frac > 0.5


def test_all_black_frames_return_zeros_without_nan():
    cfg = load_crowd_config()
    black = np.zeros((120, 160), dtype=np.uint8)
    flow = dense_flow(black, black, cfg)
    speed, frac = flow_magnitude_stats(flow, min_speed_px_s=float(cfg["min_speed_px_s"]), dt=0.04)
    assert speed == 0.0
    assert frac == 0.0
    assert math.isfinite(speed) and math.isfinite(frac)

    # Also check invalid/zero dt does not yield NaN or ZeroDivisionError
    speed_bad_dt, frac_bad_dt = flow_magnitude_stats(np.ones((10, 10, 2), dtype=np.float32) * 5.0, 5.0, dt=0.0)
    assert speed_bad_dt == 0.0
    assert frac_bad_dt == 0.0


def test_dt_normalises_speed_across_sampling_intervals():
    # Same 10 px/s velocity sampled at dt=0.1s (1 px shift) vs dt=0.5s (5 px shift)
    flow_dense = np.zeros((10, 10, 2), dtype=np.float32)
    flow_dense[..., 0] = 1.0
    flow_sparse = np.zeros((10, 10, 2), dtype=np.float32)
    flow_sparse[..., 0] = 5.0

    s_dense, f_dense = flow_magnitude_stats(flow_dense, min_speed_px_s=5.0, dt=0.1)
    s_sparse, f_sparse = flow_magnitude_stats(flow_sparse, min_speed_px_s=5.0, dt=0.5)
    assert s_dense == pytest.approx(10.0)
    assert s_sparse == pytest.approx(10.0)
    assert f_dense == pytest.approx(1.0)
    assert f_sparse == pytest.approx(1.0)


def test_plot_flow_speed_cli_creates_plot(tmp_path: Path):
    video_path = tmp_path / "synthetic_crowd.avi"
    out_png = tmp_path / "outputs" / "flow.png"

    fps = 10.0
    width, height = 160, 120
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    assert writer.isOpened()

    rng = np.random.default_rng(123)
    base = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
    base = cv2.GaussianBlur(base, (5, 5), 1.5)
    try:
        for idx in range(15):
            shift = 0 if idx < 5 else (idx - 4) * 3
            mat = np.float32([[1, 0, shift], [0, 1, 0]])
            gray = cv2.warpAffine(base, mat, (width, height), borderMode=cv2.BORDER_REFLECT)
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            writer.write(bgr)
    finally:
        writer.release()

    repo_root = Path(__file__).resolve().parents[1]
    proc = subprocess.run(
        [
            sys.executable,
            str(repo_root / "scripts" / "plot_flow_speed.py"),
            "--video",
            str(video_path),
            "--step-seconds",
            "0.2",
            "--config",
            str(repo_root / "configs" / "default.yaml"),
            "--out",
            str(out_png),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_png.exists() and out_png.stat().st_size > 0
    assert "frames_used=" in proc.stdout
    assert "max_speed=" in proc.stdout
