#!/usr/bin/env python3
"""Diagnose Farneback optical-flow speed degradation at 0.5 s sampling vs. native frames."""
from __future__ import annotations

import argparse
import itertools
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from threat_detection.detectors.crowd import dense_flow, flow_magnitude_stats, to_gray_small
from threat_detection.detectors.crowd_eval_utils import load_events_csv


def _resolve_clip(clip_str: str) -> Path:
    p = Path(clip_str)
    return p if p.exists() else _REPO_ROOT / p


def _read_interval_grays(
    clip_path: Path,
    onset_s: float,
    max_width: int,
    normal_window_s: float = 10.0,
    panic_window_s: float = 10.0,
) -> tuple[float, list[tuple[float, np.ndarray]], list[tuple[float, np.ndarray]]]:
    """Read grayscale resized frames for the normal and panic windows around ``onset_s``."""
    cap = cv2.VideoCapture(str(clip_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video source: {clip_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if fps <= 0.0:
        fps = 30.0

    norm_start = max(0.0, onset_s - normal_window_s)
    panic_end = onset_s + panic_window_s

    normal_frames: list[tuple[float, np.ndarray]] = []
    panic_frames: list[tuple[float, np.ndarray]] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / fps
            if t > panic_end:
                break
            if norm_start <= t < onset_s:
                normal_frames.append((t, to_gray_small(frame, max_width=max_width)))
            elif onset_s <= t <= panic_end:
                panic_frames.append((t, to_gray_small(frame, max_width=max_width)))
            idx += 1
    finally:
        cap.release()

    return fps, normal_frames, panic_frames


def _mean_pair_speed(
    frames: list[tuple[float, np.ndarray]],
    stride: int,
    params: Mapping[str, Any],
    min_speed_px_s: float,
) -> float:
    if len(frames) <= stride:
        return 0.0
    speeds: list[float] = []
    for i in range(stride, len(frames), stride):
        t0, g0 = frames[i - stride]
        t1, g1 = frames[i]
        dt = t1 - t0
        if dt <= 0.0:
            continue
        flow = dense_flow(g0, g1, params)
        spd, _ = flow_magnitude_stats(flow, min_speed_px_s=min_speed_px_s, dt=dt)
        speeds.append(spd)
    return float(np.mean(speeds)) if speeds else 0.0


def evaluate_farneback_params(
    clip_data: list[tuple[str, float, list[tuple[float, np.ndarray]], list[tuple[float, np.ndarray]]]],
    params: Mapping[str, Any],
    every_seconds: float,
    min_speed_px_s: float,
) -> list[dict[str, float | str]]:
    """Compute native vs. sampled normal & panic mean speeds and ratios for all clips."""
    rows: list[dict[str, float | str]] = []
    for clip_name, fps, norm_frames, panic_frames in clip_data:
        step = max(1, round(fps * every_seconds))
        nat_norm = _mean_pair_speed(norm_frames, 1, params, min_speed_px_s)
        smp_norm = _mean_pair_speed(norm_frames, step, params, min_speed_px_s)
        nat_panic = _mean_pair_speed(panic_frames, 1, params, min_speed_px_s)
        smp_panic = _mean_pair_speed(panic_frames, step, params, min_speed_px_s)

        norm_ratio = smp_norm / nat_norm if nat_norm > 1e-6 else 0.0
        panic_ratio = smp_panic / nat_panic if nat_panic > 1e-6 else 0.0
        rows.append(
            {
                "clip": clip_name,
                "native_normal": nat_norm,
                "sampled_normal": smp_norm,
                "normal_ratio": norm_ratio,
                "native_panic": nat_panic,
                "sampled_panic": smp_panic,
                "panic_ratio": panic_ratio,
            }
        )
    return rows


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=Path, default=Path("data/labels/umn_events.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument(
        "--grid",
        action="store_true",
        help="Sweep Farneback levels in {3,5} x winsize in {15,21,31}",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run native vs. 0.5 s Farneback speed diagnosis (and optional Farneback grid)."""
    args = build_parser().parse_args(argv)
    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    every_seconds = float(cfg["sampling"]["every_seconds"])
    crowd_cfg = dict(cfg["crowd"])
    max_width = int(crowd_cfg["max_width"])
    min_speed = float(crowd_cfg["min_speed_px_s"])

    events = load_events_csv(args.events)
    clip_data = []
    for ev in events:
        if ev["abnormal_start_s"] is None:
            continue
        p = _resolve_clip(str(ev["clip_path"]))
        fps, nf, pf = _read_interval_grays(p, float(ev["abnormal_start_s"]), max_width=max_width)
        clip_data.append((p.name, fps, nf, pf))

    rows = evaluate_farneback_params(clip_data, crowd_cfg, every_seconds, min_speed)
    print(f"{'clip':<18} | {'nat_norm':>8} | {'smp_norm':>8} | {'norm_ratio':>10} | {'nat_pan':>8} | {'smp_pan':>8} | {'panic_ratio':>11}")
    print("-" * 86)
    for r in rows:
        print(
            f"{r['clip']:<18} | {r['native_normal']:>8.2f} | {r['sampled_normal']:>8.2f} | "
            f"{r['normal_ratio']:>10.3f} | {r['native_panic']:>8.2f} | {r['sampled_panic']:>8.2f} | "
            f"{r['panic_ratio']:>11.3f}"
        )
    mean_norm_r = float(np.mean([r["normal_ratio"] for r in rows]))
    mean_panic_r = float(np.mean([r["panic_ratio"] for r in rows]))
    print("-" * 86)
    print(f"{'MEAN':<18} | {'':>8} | {'':>8} | {mean_norm_r:>10.3f} | {'':>8} | {'':>8} | {mean_panic_r:>11.3f}")

    if args.grid:
        print("\nFarneback grid (levels in {3,5} x winsize in {15,21,31}):")
        print(f"{'levels':>6} | {'winsize':>7} | {'mean_norm_ratio':>15} | {'mean_panic_ratio':>16} | {'|1-panic_r|':>11}")
        print("-" * 66)
        for levels, winsize in itertools.product((3, 5), (15, 21, 31)):
            cand = {**crowd_cfg, "levels": levels, "winsize": winsize}
            g_rows = evaluate_farneback_params(clip_data, cand, every_seconds, min_speed)
            mn = float(np.mean([r["normal_ratio"] for r in g_rows]))
            mp = float(np.mean([r["panic_ratio"] for r in g_rows]))
            print(f"{levels:>6} | {winsize:>7} | {mn:>15.3f} | {mp:>16.3f} | {abs(1.0 - mp):>11.3f}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

