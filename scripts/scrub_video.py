#!/usr/bin/env python3
"""Save timestamped thumbnail contact sheets to help annotate event onset times."""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from threat_detection.detectors.crowd_eval_utils import load_csv_dicts, load_events_csv


def _resolve_clip_path(clip_path: Path) -> Path:
    if clip_path.exists():
        return clip_path
    alt = _REPO_ROOT / clip_path
    return alt if alt.exists() else clip_path


def save_contact_sheet(
    video_path: Path,
    out_path: Path,
    step_seconds: float = 0.5,
    cols: int = 5,
    thumb_width: int = 240,
    max_per_sheet: int = 30,
) -> tuple[int, list[Path]]:
    """Sample frames every ``step_seconds`` and save one or more contact sheet PNGs."""
    resolved = _resolve_clip_path(video_path)
    cap = cv2.VideoCapture(str(resolved))
    if not cap.isOpened():
        raise OSError(f"Cannot open video source: {resolved}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.0:
        fps = 25.0
    frame_step = 1 if step_seconds <= 0.0 else max(1, round(fps * step_seconds))

    thumbs: list[np.ndarray] = []
    idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if idx % frame_step == 0:
                t = idx / fps
                h, w = frame.shape[:2]
                scale = thumb_width / float(w)
                new_h = max(1, round(h * scale))
                resized = cv2.resize(frame, (thumb_width, new_h), interpolation=cv2.INTER_AREA)
                label = f"#{idx} t={t:.2f}s"
                cv2.rectangle(resized, (0, 0), (thumb_width, 22), (0, 0, 0), thickness=-1)
                cv2.putText(resized, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
                thumbs.append(resized)
            idx += 1
    finally:
        cap.release()

    if not thumbs:
        return 0, []

    cols = max(1, cols)
    per_sheet = max(1, int(max_per_sheet))
    chunks = [thumbs[i : i + per_sheet] for i in range(0, len(thumbs), per_sheet)]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    th, tw = thumbs[0].shape[:2]

    for page_idx, chunk in enumerate(chunks, start=1):
        rows = math.ceil(len(chunk) / cols)
        canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
        for i, thumb in enumerate(chunk):
            r, c = divmod(i, cols)
            canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = thumb
        if len(chunks) == 1:
            page_path = out_path
        else:
            page_path = out_path.with_name(f"{out_path.stem}_part{page_idx:02d}{out_path.suffix}")
        cv2.imwrite(str(page_path), canvas)
        saved_paths.append(page_path)

    return len(thumbs), saved_paths


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=None, help="Path to a single input video")
    parser.add_argument(
        "--all",
        action="store_true",
        help="Generate contact sheets for every clip in --events",
    )
    parser.add_argument(
        "--events",
        type=Path,
        default=Path("data/labels/umn_events.csv"),
        help="Events CSV used with --all (default: data/labels/umn_events.csv)",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Manifest CSV (e.g. data/manifests/ucf_crime_manifest.csv) to generate contact sheets for readable clips",
    )
    parser.add_argument("--step-seconds", type=float, default=0.5, help="Thumbnail interval in seconds (default: 0.5)")
    parser.add_argument("--cols", type=int, default=5, help="Columns in contact sheet (default: 5)")
    parser.add_argument(
        "--max-per-sheet",
        type=int,
        default=30,
        help="Max thumbnails per PNG before splitting into _part01, _part02, ... (default: 30)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Output PNG path for single --video (default: outputs/scrub/<clip>.png)",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/scrub"),
        help="Output directory when using --all (default: outputs/scrub)",
    )
    return parser


def _scrub_clip_list(
    clip_paths: list[Path],
    out_dir: Path,
    step_seconds: float,
    cols: int,
    max_per_sheet: int,
) -> int:
    for clip_path in clip_paths:
        out_path = out_dir / f"{clip_path.stem}.png"
        try:
            count, pages = save_contact_sheet(
                clip_path,
                out_path,
                step_seconds=step_seconds,
                cols=cols,
                max_per_sheet=max_per_sheet,
            )
        except OSError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        print(f"clip={clip_path.name} | thumbnails={count} | pages={[str(p) for p in pages]}")
    return 0


def main(argv: list[str] | None = None) -> int:
    """Build contact sheet PNGs for manual event onset scrubbing."""
    args = build_parser().parse_args(argv)
    if not args.all and args.video is None and args.manifest is None:
        raise ValueError("Provide either --video PATH, --all, or --manifest PATH")

    if args.manifest is not None:
        rows = load_csv_dicts(args.manifest)
        clip_paths = [
            Path(str(row["path"]).strip())
            for row in rows
            if str(row.get("path", "")).strip()
            and str(row.get("readable", "true")).strip().lower() not in {"false", "0", "no"}
        ]
        if not clip_paths:
            print(f"No readable clips found in {args.manifest}", file=sys.stderr)
            return 1
        return _scrub_clip_list(clip_paths, args.out_dir, args.step_seconds, args.cols, args.max_per_sheet)

    if args.all:
        events = load_events_csv(args.events)
        if not events:
            print(f"No clips found in {args.events}", file=sys.stderr)
            return 1
        clip_paths = [Path(str(ev["clip_path"])) for ev in events]
        return _scrub_clip_list(clip_paths, args.out_dir, args.step_seconds, args.cols, args.max_per_sheet)

    out_path = args.out if args.out is not None else args.out_dir / f"{args.video.stem}.png"
    count, pages = save_contact_sheet(
        args.video,
        out_path,
        step_seconds=args.step_seconds,
        cols=args.cols,
        max_per_sheet=args.max_per_sheet,
    )
    print(f"thumbnails={count} | pages={[str(p) for p in pages]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
