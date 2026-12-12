#!/usr/bin/env python3
"""Resumable local CLI helper for verifying RoadAccidents event windows on PC."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from threat_detection.data.windows import load_verified_events_csv
from threat_detection.features.extract import VIDEO_EXTENSIONS

FIELDNAMES = ["video_path", "class", "event_start_s", "event_end_s", "source"]


def load_verified_video_ids(csv_path: Path) -> set[str]:
    """Return already-verified `video_id` stems from an existing verified CSV."""
    if not csv_path.exists():
        return set()
    return {ev.video_id for ev in load_verified_events_csv(csv_path)}


def append_verified_interval(
    csv_path: Path,
    video_path: Path,
    class_name: str,
    start_s: float,
    end_s: float,
    source: str = "pc_verified",
) -> None:
    """Validate and append one verified event interval row to `csv_path`."""
    if start_s < 0.0 or end_s <= start_s:
        raise ValueError(f"Invalid interval [{start_s}, {end_s}]")
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        if write_header:
            writer.writeheader()
        writer.writerow(
            {
                "video_path": video_path.as_posix(),
                "class": class_name,
                "event_start_s": round(start_s, 3),
                "event_end_s": round(end_s, 3),
                "source": source,
            }
        )


def _video_duration_s(video_path: Path) -> float | None:
    try:
        import cv2
    except ImportError:
        return None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
    cap.release()
    return round(frames / fps, 2) if fps > 0 and frames > 0 else None


SCENARIO_FOLDERS = {
    "abuse": ("Abuse", "abuse_verified.csv"),
    "assault": ("Assault", "assault_verified.csv"),
    "fighting": ("Fighting", "fighting_verified.csv"),
    "roadaccidents": ("RoadAccidents", "road_accidents_verified.csv"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scenario",
        default=None,
        help="Optional scenario name (Abuse, Assault, Fighting, RoadAccidents) to set default dirs/CSV.",
    )
    parser.add_argument("--videos-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--class-name", default=None)
    parser.add_argument("--ucf-root", type=Path, default=Path("data/raw/ucf_crime"))
    parser.add_argument("--list-only", action="store_true", help="List pending videos without prompting.")
    args = parser.parse_args(argv)

    scenario_key = (args.scenario or "roadaccidents").strip().lower()
    folder_default, csv_default = SCENARIO_FOLDERS.get(
        scenario_key,
        (args.scenario or "RoadAccidents", f"{scenario_key}_verified.csv"),
    )
    videos_dir = args.videos_dir or (args.ucf_root / folder_default)
    out_csv = args.out or (Path("data/labels") / csv_default)
    class_name = args.class_name or folder_default

    if not videos_dir.exists():
        print(f"Videos directory not found: {videos_dir}", file=sys.stderr)
        return 1

    done_ids = load_verified_video_ids(out_csv)
    pending = [
        p
        for p in sorted(videos_dir.iterdir())
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS and p.stem not in done_ids
    ]
    print(f"Scenario={class_name} | Verified={len(done_ids)} | Pending={len(pending)} in {videos_dir}")
    if args.list_only:
        for p in pending[:20]:
            print(f"  {p.stem}")
        return 0

    for idx, vid in enumerate(pending, 1):
        dur = _video_duration_s(vid)
        dur_str = f"{dur:.2f}s" if dur is not None else "unknown duration"
        raw = input(f"[{idx}/{len(pending)}] {vid.stem} ({dur_str}) start,end (or s=skip, q=quit): ").strip()
        if raw.lower() == "q":
            break
        if raw.lower() in ("", "s"):
            continue
        try:
            s_str, e_str = [x.strip() for x in raw.split(",")]
            s_val, e_val = float(s_str), float(e_str)
            if dur is not None and e_val > dur + 1.0:
                print(f"  Rejected: end {e_val}s exceeds video duration {dur:.2f}s")
                continue
            append_verified_interval(out_csv, vid, class_name, s_val, e_val)
            print(f"  Saved {vid.stem}: [{s_val}, {e_val}]")
        except (ValueError, OSError) as exc:
            print(f"  Invalid entry ({exc}); skipping")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
