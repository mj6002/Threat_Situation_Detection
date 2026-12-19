#!/usr/bin/env python3
"""Export cached ByteTrack person tracks (`data/processed/tracks/<stem>.json`) for videos."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from threat_detection.detection.person_detector import PersonDetector
from threat_detection.features.extract import VIDEO_EXTENSIONS
from threat_detection.tracking.bytetrack import export_tracks_json


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_path", type=Path, help="Video file or directory of videos.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/tracks"))
    parser.add_argument("--every-seconds", type=float, default=0.5)
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--backend", default="auto", choices=["auto", "ultralytics", "torchvision"])
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--limit", type=int, default=None, help="Process at most N pending videos (for preflight).")
    parser.add_argument("--out-flat", action="store_true", help="Write <stem>.json directly in --out-dir.")
    args = parser.parse_args(argv)

    if not args.input_path.exists():
        print(f"Input path does not exist: {args.input_path}", file=sys.stderr)
        return 1

    videos = (
        [args.input_path]
        if args.input_path.is_file()
        else sorted(p for p in args.input_path.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS)
    )
    if not videos:
        print(f"No video files found under {args.input_path}")
        return 0

    detector = PersonDetector(conf=args.conf, backend=args.backend, device=args.device)
    processed = 0
    for idx, vid in enumerate(videos, 1):
        out_json = (
            args.out_dir / f"{vid.stem}.json"
            if args.out_flat or args.input_path.is_file()
            else args.out_dir / vid.parent.name / f"{vid.stem}.json"
        )
        if out_json.exists():
            print(f"[{idx}/{len(videos)}] skip existing {out_json}")
            continue
        if args.limit is not None and processed >= args.limit:
            print(f"Reached --limit {args.limit}; stopping.")
            break
        out_json.parent.mkdir(parents=True, exist_ok=True)
        export_tracks_json(vid, out_json, detector, every_seconds=args.every_seconds)
        processed += 1
        print(f"[{idx}/{len(videos)}] wrote {out_json}")
    print(f"Done: processed={processed}, total_seen={len(videos)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
