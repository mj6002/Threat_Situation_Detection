#!/usr/bin/env python3
"""Save a timestamped thumbnail contact sheet to help annotate event onset times."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np


def save_contact_sheet(
    video_path: Path,
    out_path: Path,
    step_seconds: float = 0.5,
    cols: int = 5,
    thumb_width: int = 240,
) -> int:
    """Sample frames every ``step_seconds``, overlay frame index & timestamp, and save a grid PNG."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video source: {video_path}")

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
                print(label)
            idx += 1
    finally:
        cap.release()

    if not thumbs:
        return 0

    cols = max(1, cols)
    rows = math.ceil(len(thumbs) / cols)
    th, tw = thumbs[0].shape[:2]
    canvas = np.zeros((rows * th, cols * tw, 3), dtype=np.uint8)
    for i, thumb in enumerate(thumbs):
        r, c = divmod(i, cols)
        canvas[r * th : (r + 1) * th, c * tw : (c + 1) * tw] = thumb

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    return len(thumbs)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True, help="Path to input video")
    parser.add_argument("--step-seconds", type=float, default=0.5, help="Thumbnail interval in seconds (default: 0.5)")
    parser.add_argument("--cols", type=int, default=5, help="Columns in contact sheet (default: 5)")
    parser.add_argument("--out", type=Path, default=None, help="Output PNG path (default: outputs/scrub/<name>.png)")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Build contact sheet PNG for manual event onset scrubbing."""
    args = build_parser().parse_args(argv)
    out_path = args.out if args.out is not None else Path("outputs") / "scrub" / f"{args.video.stem}_sheet.png"
    count = save_contact_sheet(args.video, out_path, step_seconds=args.step_seconds, cols=args.cols)
    print(f"thumbnails={count} | saved={out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

