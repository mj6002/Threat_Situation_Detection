#!/usr/bin/env python3
"""Score all clips listed in an events CSV once and cache segment features and predictions."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from threat_detection.detectors.crowd import CrowdDetector, to_gray_small
from threat_detection.detectors.crowd_eval_utils import iter_sliding_segments, load_events_csv

SCORE_COLUMNS = [
    "clip_path",
    "scene_id",
    "seg_idx",
    "start",
    "end",
    "score",
    "confidence",
    "speed",
    "speed_rise",
    "divergence",
    "direction_entropy",
    "motion_energy",
    "motion_energy_rise",
    "moving_fraction",
    "valid_pairs",
    "warmed_up",
    "baseline_mean",
    "baseline_std",
    "energy_baseline_mean",
    "energy_baseline_std",
    "contrib_bias",
    "contrib_speed_rise",
    "contrib_divergence",
    "contrib_direction_entropy",
    "contrib_abs_speed",
    "baseline_speed",
    "inference_ms",
    "frame_width",
    "frame_height",
]


def compute_config_hash(cfg: dict[str, Any]) -> str:
    """Return a short deterministic hash of sampling and crowd configuration."""
    payload = {"sampling": cfg.get("sampling", {}), "crowd": cfg.get("crowd", {})}
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:8]


def _resolve_clip_path(clip_path_str: str) -> Path:
    p = Path(clip_path_str)
    if p.exists():
        return p
    alt = _REPO_ROOT / clip_path_str
    return alt if alt.exists() else p


def score_crowd_dataset(
    events_path: Path,
    config_path: Path,
    hop_seconds: float | None = None,
) -> tuple[list[dict[str, Any]], str]:
    """Run ``CrowdDetector`` sequentially per clip and return cached feature/score rows."""
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    sampling_cfg = cfg["sampling"]
    every_seconds = float(sampling_cfg["every_seconds"])
    frames_per_segment = int(sampling_cfg["frames_per_segment"])
    crowd_cfg = cfg["crowd"]
    hop = float(hop_seconds) if hop_seconds is not None else float(crowd_cfg.get("eval_hop_s", 0.5))
    cfg_for_hash = dict(cfg)
    if hop_seconds is not None:
        cfg_for_hash["crowd"] = {**crowd_cfg, "eval_hop_s": hop}
    cfg_hash = compute_config_hash(cfg_for_hash)
    max_width = int(crowd_cfg["max_width"])

    detector = CrowdDetector(crowd_cfg)
    events = load_events_csv(events_path)
    rows: list[dict[str, Any]] = []

    for ev in events:
        clip_str = str(ev["clip_path"])
        resolved = _resolve_clip_path(clip_str)
        detector.reset()

        segments = iter_sliding_segments(
            str(resolved),
            every_seconds=every_seconds,
            frames_per_segment=frames_per_segment,
            hop_seconds=hop,
        )
        for seg_idx, seg in enumerate(segments):
            t0 = time.perf_counter()
            out = detector.predict(seg)
            inference_ms = (time.perf_counter() - t0) * 1000.0

            proc_w, proc_h = 0, 0
            if seg.frames and seg.frames[0] is not None:
                gray = to_gray_small(np.asarray(seg.frames[0]), max_width=max_width)
                if gray.ndim == 2:
                    proc_h, proc_w = gray.shape

            meta = out.meta
            contrib = meta.get("contributions", {})
            speed = float(meta.get("speed", 0.0))
            rows.append(
                {
                    "clip_path": clip_str,
                    "scene_id": ev["scene_id"],
                    "seg_idx": seg_idx,
                    "start": seg.start,
                    "end": seg.end,
                    "score": out.score,
                    "confidence": out.confidence,
                    "speed": speed,
                    "speed_rise": meta.get("speed_rise", 0.0),
                    "divergence": meta.get("divergence", 0.0),
                    "direction_entropy": meta.get("direction_entropy", 0.0),
                    "motion_energy": meta.get("motion_energy", 0.0),
                    "motion_energy_rise": meta.get("motion_energy_rise", 0.0),
                    "moving_fraction": meta.get("moving_fraction", 0.0),
                    "valid_pairs": meta.get("valid_pairs", 0),
                    "warmed_up": meta.get("warmed_up", False),
                    "baseline_mean": meta.get("baseline_mean", 0.0),
                    "baseline_std": meta.get("baseline_std", 0.0),
                    "energy_baseline_mean": meta.get("energy_baseline_mean", 0.0),
                    "energy_baseline_std": meta.get("energy_baseline_std", 0.0),
                    "contrib_bias": contrib.get("bias", 0.0),
                    "contrib_speed_rise": contrib.get("speed_rise", 0.0),
                    "contrib_divergence": contrib.get("divergence", 0.0),
                    "contrib_direction_entropy": contrib.get("direction_entropy", 0.0),
                    "contrib_abs_speed": contrib.get("abs_speed", 0.0),
                    "baseline_speed": speed,
                    "inference_ms": round(inference_ms, 4),
                    "frame_width": proc_w,
                    "frame_height": proc_h,
                }
            )
    return rows, cfg_hash


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--events",
        type=Path,
        default=Path("data/labels/umn_events.csv"),
        help="Input clip events CSV (default: data/labels/umn_events.csv)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Config YAML path (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output cached scores CSV (default: outputs/scores/crowd_umn_<config_hash>.csv)",
    )
    parser.add_argument(
        "--hop",
        type=float,
        default=None,
        help="Sliding-window hop in seconds (default: crowd.eval_hop_s; 0 = non-overlapping)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Score dataset segments and write cached CSV."""
    args = build_parser().parse_args(argv)
    rows, cfg_hash = score_crowd_dataset(args.events, args.config, args.hop)
    out_path = args.out if args.out is not None else Path("outputs") / "scores" / f"crowd_umn_{cfg_hash}.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SCORE_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    print(f"segments={len(rows)} | config_hash={cfg_hash} | saved={out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

