#!/usr/bin/env python3
"""Run ThreatPipeline (currently CrowdDetector-only) on a video and write a summary CSV."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from threat_detection.alerts.temporal import PersistenceAlerter
from threat_detection.detectors.crowd import CrowdDetector
from threat_detection.detectors.crowd_eval_utils import iter_sliding_segments
from threat_detection.pipeline import ThreatPipeline

CSV_COLUMNS = [
    "start",
    "end",
    "crowd_score",
    "confidence",
    "fused_score",
    "uncertain",
    "alert",
]


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Path to input video file")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to YAML config file (default: configs/default.yaml)",
    )
    parser.add_argument(
        "--hop",
        type=float,
        default=None,
        help="Sliding-window hop in seconds (default: crowd.eval_hop_s; 0 = non-overlapping)",
    )
    parser.add_argument(
        "--crowd-override-yaml",
        type=Path,
        default=None,
        help="Optional YAML file (e.g. crowd_tuning_suggestion.yaml) applied in memory without editing config",
    )
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Output CSV path (default: outputs/demo_<name>.csv)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run ThreatPipeline over sampled video segments and save results CSV."""
    args = build_parser().parse_args(argv)
    out_csv = args.out_csv if args.out_csv is not None else Path("outputs") / f"demo_{args.video.stem}.csv"

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    crowd_cfg = dict(cfg["crowd"])
    if args.crowd_override_yaml is not None:
        with args.crowd_override_yaml.open("r", encoding="utf-8") as fh:
            ov = yaml.safe_load(fh) or {}
        if "crowd_model" in ov and isinstance(ov["crowd_model"], dict):
            crowd_cfg["model"] = ov["crowd_model"]
        else:
            section = ov.get("suggested_crowd", ov.get("crowd", ov))
            if isinstance(section, dict):
                crowd_cfg.update(section)

    sampling_cfg = cfg["sampling"]
    fusion_cfg = cfg["fusion"]
    alerts_cfg = cfg["alerts"]
    hop = float(args.hop) if args.hop is not None else float(crowd_cfg.get("eval_hop_s", 0.5))

    crowd_detector = CrowdDetector(crowd_cfg)
    crowd_detector.reset()
    alerter = PersistenceAlerter(
        threshold=float(alerts_cfg["threshold"]),
        min_consecutive=int(alerts_cfg["min_consecutive"]),
        cooldown_seconds=float(alerts_cfg["cooldown_seconds"]),
    )
    pipeline = ThreatPipeline(
        detectors=[crowd_detector],
        alerter=alerter,
        weights=dict(fusion_cfg["weights"]),
        min_confidence=float(fusion_cfg["min_confidence"]),
        fusion_mode=str(fusion_cfg["mode"]),
    )

    rows: list[dict[str, object]] = []
    first_alert_time: float | None = None
    alert_count = 0

    for segment in iter_sliding_segments(
        str(args.video),
        every_seconds=float(sampling_cfg["every_seconds"]),
        frames_per_segment=int(sampling_cfg["frames_per_segment"]),
        hop_seconds=hop,
    ):
        result = pipeline.process_segment(segment)
        crowd_out = result.outputs[0]
        alert_str = "ALERT" if result.alert else ""
        print(
            f"t={result.timestamp:6.2f}s | crowd={crowd_out.score:.3f} | "
            f"conf={crowd_out.confidence:.3f} | fused={result.fused.score:.3f}"
            + (f" | {alert_str}" if alert_str else "")
        )
        if result.alert:
            alert_count += 1
            if first_alert_time is None:
                first_alert_time = result.timestamp

        rows.append(
            {
                "start": segment.start,
                "end": segment.end,
                "crowd_score": crowd_out.score,
                "confidence": crowd_out.confidence,
                "fused_score": result.fused.score,
                "uncertain": result.fused.uncertain,
                "alert": result.alert,
            }
        )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    first_str = f"{first_alert_time:.2f}s" if first_alert_time is not None else "none"
    print(f"segments={len(rows)} | alerts={alert_count} | first_alert={first_str} | csv={out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
