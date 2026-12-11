#!/usr/bin/env python3
"""Generate segment-level ground-truth labels from a clip-level UMN events CSV."""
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

from threat_detection.detectors.crowd_eval_utils import (
    check_segment_label_counts,
    iter_sliding_segments,
    label_segment_interval,
    load_events_csv,
)

LABEL_COLUMNS = ["clip_path", "scene_id", "seg_idx", "start", "end", "label"]


def resolve_clip_path(clip_path_str: str) -> Path:
    """Resolve a clip path directly or relative to repository root."""
    p = Path(clip_path_str)
    if p.exists():
        return p
    alt = _REPO_ROOT / clip_path_str
    return alt if alt.exists() else p


def generate_segment_labels(
    events_path: Path,
    config_path: Path,
    min_overlap: float | None = None,
    hop_seconds: float | None = None,
) -> list[dict[str, object]]:
    """Build pipeline segments for every clip in ``events_path`` and label each segment."""
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    sampling_cfg = cfg["sampling"]
    every_seconds = float(sampling_cfg["every_seconds"])
    frames_per_segment = int(sampling_cfg["frames_per_segment"])
    crowd_cfg = cfg.get("crowd", {})
    overlap_thresh = (
        float(min_overlap)
        if min_overlap is not None
        else float(crowd_cfg.get("label_min_overlap_fraction", 0.5))
    )
    hop = float(hop_seconds) if hop_seconds is not None else float(crowd_cfg.get("eval_hop_s", 0.5))

    events = load_events_csv(events_path)
    if not events:
        raise ValueError(f"No clip rows found in {events_path}")
    missing_onsets = [str(ev["clip_path"]) for ev in events if ev["abnormal_start_s"] is None]
    if missing_onsets:
        raise ValueError(
            "Refusing to generate segment labels: missing abnormal_start_s for "
            f"{len(missing_onsets)} clip(s) (first: {missing_onsets[0]}). "
            "Annotate all panic onset times first."
        )
    rows: list[dict[str, object]] = []
    for ev in events:
        clip_str = str(ev["clip_path"])
        resolved = resolve_clip_path(clip_str)
        segments = iter_sliding_segments(
            str(resolved),
            every_seconds=every_seconds,
            frames_per_segment=frames_per_segment,
            hop_seconds=hop,
        )
        for seg_idx, seg in enumerate(segments):
            lbl = label_segment_interval(
                seg_start=seg.start,
                seg_end=seg.end,
                abnormal_start_s=ev["abnormal_start_s"],
                abnormal_end_s=ev["abnormal_end_s"],
                min_overlap=overlap_thresh,
            )
            rows.append(
                {
                    "clip_path": clip_str,
                    "scene_id": ev["scene_id"],
                    "seg_idx": seg_idx,
                    "start": seg.start,
                    "end": seg.end,
                    "label": lbl,
                }
            )
    return rows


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
        default=Path("outputs/labels/umn_segments.csv"),
        help="Output segment labels CSV (default: outputs/labels/umn_segments.csv)",
    )
    parser.add_argument(
        "--min-overlap",
        type=float,
        default=None,
        help="Minimum overlap fraction with abnormal interval (default: crowd.label_min_overlap_fraction)",
    )
    parser.add_argument(
        "--hop",
        type=float,
        default=None,
        help="Sliding-window hop in seconds (default: crowd.eval_hop_s; 0 = non-overlapping)",
    )
    parser.add_argument(
        "--min-abnormal",
        type=int,
        default=3,
        help="Minimum abnormal segments required per clip (default: 3)",
    )
    parser.add_argument(
        "--truncated-clips",
        type=str,
        default=None,
        help="Comma-separated clip filenames allowed < --min-abnormal (default: crowd.eval_truncated_clips)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Generate segment labels CSV, sanity-check counts, and print summary."""
    args = build_parser().parse_args(argv)
    try:
        rows = generate_segment_labels(args.events, args.config, args.min_overlap, args.hop)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    if args.truncated_clips is not None:
        truncated = [c.strip() for c in args.truncated_clips.split(",") if c.strip()]
    else:
        truncated = [str(c) for c in cfg.get("crowd", {}).get("eval_truncated_clips", [])]

    try:
        per_clip, warnings = check_segment_label_counts(
            rows, min_abnormal=args.min_abnormal, truncated_clips=truncated
        )
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for w in warnings:
        print(w, file=sys.stderr)
    for item in per_clip:
        note = " [truncated exception]" if item["truncated_exception"] else ""
        print(
            f"  {item['clip_name']:<18} total={item['total']:>2} "
            f"normal={item['normal']:>2} abnormal={item['abnormal']:>2}{note}"
        )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=LABEL_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    abnormal = sum(int(r["label"]) for r in rows)
    print(f"segments={len(rows)} | abnormal={abnormal} | normal={len(rows) - abnormal} | saved={args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

