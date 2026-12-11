#!/usr/bin/env python3
"""Plot dense optical-flow speed (pixels/s) and moving-pixel fraction over time for a video."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from threat_detection.detectors.crowd import (
    dense_flow,
    flow_magnitude_stats,
    load_crowd_config,
    to_gray_small,
)


def compute_video_flow_series(
    video_path: Path,
    step_seconds: float,
    crowd_cfg: dict[str, float | int],
) -> tuple[list[float], list[float], list[float], int]:
    """Sample frames from ``video_path`` and compute flow speed (px/s) and moving fraction."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video source: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.0:
        fps = 25.0

    frame_step = 1 if step_seconds <= 0.0 else max(1, round(fps * step_seconds))
    max_width = int(crowd_cfg["max_width"])
    min_speed = float(crowd_cfg["min_speed_px_s"])

    times: list[float] = []
    speeds: list[float] = []
    moving_fractions: list[float] = []

    prev_gray: np.ndarray | None = None
    prev_time: float | None = None
    frames_used = 0
    frame_index = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_index % frame_step == 0:
                curr_time = frame_index / fps
                curr_gray = to_gray_small(frame, max_width=max_width)
                frames_used += 1
                if prev_gray is not None and prev_time is not None:
                    dt = curr_time - prev_time
                    flow = dense_flow(prev_gray, curr_gray, crowd_cfg)
                    speed, moving_frac = flow_magnitude_stats(flow, min_speed_px_s=min_speed, dt=dt)
                    times.append(curr_time)
                    speeds.append(speed)
                    moving_fractions.append(moving_frac)
                prev_gray = curr_gray
                prev_time = curr_time
            frame_index += 1
    finally:
        cap.release()

    return times, speeds, moving_fractions, frames_used


def save_flow_plot(
    times: list[float],
    speeds: list[float],
    moving_fractions: list[float],
    video_name: str,
    step_seconds: float,
    out_path: Path,
) -> None:
    """Save a two-panel plot of optical-flow speed and moving-pixel fraction over time."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, (ax_speed, ax_frac) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    mode_label = "every frame" if step_seconds <= 0.0 else f"step={step_seconds:g}s"
    fig.suptitle(f"Crowd Optical Flow Speed — {video_name} ({mode_label})")

    ax_speed.plot(times, speeds, color="#1f77b4", linewidth=1.5)
    ax_speed.set_ylabel("Speed (pixels/s)")
    ax_speed.grid(True, alpha=0.3)

    ax_frac.plot(times, moving_fractions, color="#d62728", linewidth=1.5)
    ax_frac.set_ylabel("Moving pixel fraction")
    ax_frac.set_xlabel("Time (s)")
    ax_frac.set_ylim(0.0, 1.05)
    ax_frac.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Path to input video file")
    parser.add_argument(
        "--step-seconds",
        type=float,
        default=0.0,
        help="Sampling interval in seconds (default: 0 = use every frame)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config file (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output PNG path (default: outputs/flow_speed_<videoname>.png)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run flow computation, save plot, and print summary statistics."""
    args = build_parser().parse_args(argv)
    out_path = args.out if args.out is not None else Path("outputs") / f"flow_speed_{args.video.stem}.png"

    crowd_cfg = load_crowd_config(args.config)
    times, speeds, moving_fractions, frames_used = compute_video_flow_series(
        video_path=args.video,
        step_seconds=args.step_seconds,
        crowd_cfg=crowd_cfg,
    )
    save_flow_plot(
        times=times,
        speeds=speeds,
        moving_fractions=moving_fractions,
        video_name=args.video.name,
        step_seconds=args.step_seconds,
        out_path=out_path,
    )

    if speeds:
        mean_speed = float(np.mean(speeds))
        max_idx = int(np.argmax(speeds))
        max_speed = float(speeds[max_idx])
        max_time = float(times[max_idx])
    else:
        mean_speed = 0.0
        max_speed = 0.0
        max_time = 0.0

    print(
        f"frames_used={frames_used} | mean_speed={mean_speed:.2f} px/s | "
        f"max_speed={max_speed:.2f} px/s at t={max_time:.2f}s | saved={out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

