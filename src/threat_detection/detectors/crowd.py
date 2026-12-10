"""Optical-flow helper functions for the crowd and stampede detector."""
from __future__ import annotations

import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "default.yaml"

_FARNEBACK_KEYS = ("pyr_scale", "levels", "winsize", "iterations", "poly_n", "poly_sigma")


def load_crowd_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the ``crowd`` configuration section from a YAML file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if "crowd" not in data or not isinstance(data["crowd"], dict):
        raise KeyError(f"Missing 'crowd' section in config: {path}")
    return dict(data["crowd"])


def to_gray_small(frame_bgr: np.ndarray, max_width: int) -> np.ndarray:
    """Convert a BGR (or grayscale) frame to grayscale and resize to ``width <= max_width``."""
    if frame_bgr is None or frame_bgr.size == 0:
        return np.empty((0, 0), dtype=np.uint8)

    if frame_bgr.ndim == 2:
        gray = frame_bgr
    elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 1:
        gray = frame_bgr[:, :, 0]
    else:
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)

    height, width = gray.shape[:2]
    if max_width > 0 and width > max_width:
        scale = max_width / float(width)
        new_height = max(1, round(height * scale))
        gray = cv2.resize(gray, (max_width, new_height), interpolation=cv2.INTER_AREA)

    return gray


def dense_flow(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    params: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Compute dense Farneback optical flow of shape ``(H, W, 2)`` between two grayscale frames."""
    if prev_gray.size == 0 or curr_gray.size == 0:
        return np.zeros((0, 0, 2), dtype=np.float32)
    if prev_gray.shape != curr_gray.shape:
        raise ValueError(f"Frame shapes must match, got {prev_gray.shape} and {curr_gray.shape}")

    cfg = load_crowd_config() if params is None else params
    missing = [k for k in _FARNEBACK_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"Missing Farneback config keys: {missing}")

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale=float(cfg["pyr_scale"]),
        levels=int(cfg["levels"]),
        winsize=int(cfg["winsize"]),
        iterations=int(cfg["iterations"]),
        poly_n=int(cfg["poly_n"]),
        poly_sigma=float(cfg["poly_sigma"]),
        flags=0,
    )
    return flow.astype(np.float32, copy=False)


def flow_magnitude_stats(
    flow: np.ndarray,
    min_mag: float,
    dt: float = 1.0,
) -> tuple[float, float]:
    """Return ``(mean_speed_px_per_sec, moving_fraction)`` for pixels with ``magnitude >= min_mag``.

    Flow magnitudes are computed in pixels and divided by ``dt`` (seconds between frames) so speeds
    can be compared across dense and sparse sampling rates. Returns ``(0.0, 0.0)`` when no pixels
    exceed ``min_mag`` or inputs are empty/non-positive ``dt``.
    """
    if flow.size == 0 or flow.ndim != 3 or flow.shape[2] != 2:
        return 0.0, 0.0
    if not math.isfinite(dt) or dt <= 0.0:
        return 0.0, 0.0

    mag = np.hypot(flow[..., 0], flow[..., 1])
    moving = np.isfinite(mag) & (mag >= min_mag)
    moving_count = int(np.count_nonzero(moving))
    if moving_count == 0 or mag.size == 0:
        return 0.0, 0.0

    mean_speed = float(np.mean(mag[moving]) / dt)
    moving_fraction = float(moving_count / mag.size)
    if not (math.isfinite(mean_speed) and math.isfinite(moving_fraction)):
        return 0.0, 0.0
    return mean_speed, moving_fraction
