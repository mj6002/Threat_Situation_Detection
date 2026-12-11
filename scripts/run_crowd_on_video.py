#!/usr/bin/env python3
"""Run CrowdDetector over a video using pipeline segment sampling and save CSV + plot outputs."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from threat_detection.detectors.crowd import CrowdDetector
from threat_detection.io.video import iter_segments

CSV_COLUMNS = [
    "start",
    "end",
    "score",
    "confidence",
    "speed",
    "speed_rise",
    "divergence",
    "direction_entropy",
    "moving_fraction",
    "valid_pairs",
    "warmed_up",
    "baseline_mean",
    "baseline_std",
    "contrib_bias",
    "contrib_speed_rise",
    "contrib_divergence",
    "contrib_direction_entropy",
    "contrib_abs_speed",
]


def load_full_config(config_path: Path) -> dict[str, Any]:
    """Load the full YAML configuration file."""
    with config_path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def run_crowd_on_video(video_path: Path, config_path: Path) -> list[dict[str, Any]]:
    """Sample segments with ``io.video.iter_segments`` and run ``CrowdDetector`` in order."""
    cfg = load_full_config(config_path)
    sampling_cfg = cfg["sampling"]
    every_seconds = float(sampling_cfg["every_seconds"])
    frames_per_segment = int(sampling_cfg["frames_per_segment"])

    detector = CrowdDetector(cfg.get("crowd"))
    detector.reset()

    rows: list[dict[str, Any]] = []
    for segment in iter_segments(str(video_path), every_seconds=every_seconds, frames_per_segment=frames_per_segment):
        output = detector.predict(segment)
        meta = output.meta
        contrib = meta.get("contributions", {})
        rows.append(
            {
                "start": segment.start,
                "end": segment.end,
                "score": output.score,
                "confidence": output.confidence,
                "speed": meta.get("speed", 0.0),
                "speed_rise": meta.get("speed_rise", 0.0),
                "divergence": meta.get("divergence", 0.0),
                "direction_entropy": meta.get("direction_entropy", 0.0),
                "moving_fraction": meta.get("moving_fraction", 0.0),
                "valid_pairs": meta.get("valid_pairs", 0),
                "warmed_up": meta.get("warmed_up", False),
                "baseline_mean": meta.get("baseline_mean", 0.0),
                "baseline_std": meta.get("baseline_std", 0.0),
                "contrib_bias": contrib.get("bias", 0.0),
                "contrib_speed_rise": contrib.get("speed_rise", 0.0),
                "contrib_divergence": contrib.get("divergence", 0.0),
                "contrib_direction_entropy": contrib.get("direction_entropy", 0.0),
                "contrib_abs_speed": contrib.get("abs_speed", 0.0),
            }
        )
    return rows


def write_csv(rows: list[dict[str, Any]], out_csv: Path) -> None:
    """Write segment predictions and meta features to CSV."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def save_plot(rows: list[dict[str, Any]], video_name: str, out_png: Path) -> None:
    """Plot score/confidence (top panel) and optical-flow features (bottom panel) over time."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    times = [r["end"] for r in rows]

    fig, (ax_score, ax_feat) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    fig.suptitle(f"CrowdDetector Output — {video_name}")

    ax_score.plot(times, [r["score"] for r in rows], label="score", color="#d62728", linewidth=1.8)
    ax_score.plot(
        times, [r["confidence"] for r in rows], label="confidence", color="#1f77b4", linestyle="--", linewidth=1.4
    )
    ax_score.set_ylabel("Score / Confidence")
    ax_score.set_ylim(-0.05, 1.05)
    ax_score.legend(loc="upper left")
    ax_score.grid(True, alpha=0.3)

    ax_feat.plot(times, [r["divergence"] for r in rows], label="divergence", color="#2ca02c")
    ax_feat.plot(times, [r["direction_entropy"] for r in rows], label="direction_entropy", color="#9467bd")
    ax_feat.plot(times, [r["moving_fraction"] for r in rows], label="moving_fraction", color="#8c564b", alpha=0.8)
    ax_feat.set_ylabel("Normalised features [0, 1]")
    ax_feat.set_xlabel("Segment end time (s)")
    ax_feat.set_ylim(-0.05, 1.05)
    ax_feat.grid(True, alpha=0.3)

    ax_speed = ax_feat.twinx()
    ax_speed.plot(times, [r["speed"] for r in rows], label="speed (px/s)", color="#ff7f0e", linestyle=":")
    ax_speed.set_ylabel("Speed (px/s)", color="#ff7f0e")

    lines_1, labels_1 = ax_feat.get_legend_handles_labels()
    lines_2, labels_2 = ax_speed.get_legend_handles_labels()
    ax_feat.legend(lines_1 + lines_2, labels_1 + labels_2, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Path to input video file")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config file (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Output CSV path (default: outputs/crowd_<videoname>.csv)",
    )
    parser.add_argument(
        "--out-png",
        type=Path,
        default=None,
        help="Output PNG path (default: outputs/crowd_<videoname>.png)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run CrowdDetector on a video and write CSV and PNG outputs."""
    args = build_parser().parse_args(argv)
    stem = args.video.stem
    out_csv = args.out_csv if args.out_csv is not None else Path("outputs") / f"crowd_{stem}.csv"
    out_png = args.out_png if args.out_png is not None else Path("outputs") / f"crowd_{stem}.png"

    rows = run_crowd_on_video(args.video, args.config)
    write_csv(rows, out_csv)
    save_plot(rows, args.video.name, out_png)

    max_score = max((r["score"] for r in rows), default=0.0)
    print(f"segments={len(rows)} | max_score={max_score:.3f} | csv={out_csv} | png={out_png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
