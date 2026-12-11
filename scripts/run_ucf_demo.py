#!/usr/bin/env python3
"""Run end-to-end UCF-Crime threat detection on a video or cached `.npy` features."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from threat_detection.alerts.temporal import PersistenceAlerter
from threat_detection.features.extract import CLIPS_PER_WINDOW, FEATURE_DIM, FRAMES_PER_CLIP, STRIDE, WINDOW_SECONDS
from threat_detection.models.ucf_detector import UCFThreatDetector
from threat_detection.pipeline import ThreatPipeline
from threat_detection.types import Segment


def _iter_video_3s_segments(video_path: Path, window_seconds: float = WINDOW_SECONDS) -> list[Segment]:
    """Read video sequentially into 3-second `Segment` objects with sampled frames."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 25.0
    win_frames = max(1, round(window_seconds * fps))
    min_trailing = max(1, win_frames // 3)
    target_frames = CLIPS_PER_WINDOW * FRAMES_PER_CLIP * STRIDE

    segments: list[Segment] = []
    buf: list[Any] = []
    stamps: list[float] = []
    idx = 0
    win_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            buf.append(frame)
            stamps.append(idx / fps)
            idx += 1
            if len(buf) == win_frames:
                # Subsample evenly only if window exceeds clip span budget to keep RAM bounded
                if len(buf) > target_frames:
                    pick = np.linspace(0, len(buf) - 1, num=target_frames, dtype=int)
                    frames_sel = [buf[i] for i in pick]
                    stamps_sel = [stamps[i] for i in pick]
                else:
                    frames_sel, stamps_sel = buf, stamps
                segments.append(Segment(frames=frames_sel, timestamps=stamps_sel))
                buf, stamps = [], []
                win_idx += 1

        if buf and (not segments or len(buf) >= min_trailing):
            segments.append(Segment(frames=buf, timestamps=stamps))
    finally:
        cap.release()
    return segments


def _iter_cached_feature_segments(npy_path: Path, window_seconds: float = WINDOW_SECONDS) -> list[Segment]:
    """Wrap cached `(n_windows, 512)` features into `Segment` objects for fast replay."""
    arr = np.load(npy_path).astype(np.float32, copy=False)
    if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM:
        raise ValueError(f"Expected (N, {FEATURE_DIM}) features, got {arr.shape}")
    return [
        Segment(frames=[], timestamps=[i * window_seconds, (i + 1) * window_seconds], poses=arr[i])
        for i in range(arr.shape[0])
    ]


def run_ucf_inference(
    source_path: Path,
    bundle_path: Path | None = None,
    detector: UCFThreatDetector | None = None,
    threshold: float = 0.55,
    min_consecutive: int = 2,
    cooldown_seconds: float = 15.0,
    out_dir: Path = Path("outputs/ucf_demo"),
    device: str = "auto",
    db_path: Path | None = None,
) -> dict[str, Any]:
    """Run `UCFThreatDetector` + `ThreatPipeline` + `PersistenceAlerter` and write timeline CSV + summary."""
    if detector is None:
        if bundle_path is None:
            raise ValueError("Either `bundle_path` or `detector` must be provided")
        detector = UCFThreatDetector.from_bundle(bundle_path, device=device)

    segments = (
        _iter_cached_feature_segments(source_path)
        if source_path.suffix.lower() == ".npy"
        else _iter_video_3s_segments(source_path)
    )
    alerter = PersistenceAlerter(
        threshold=threshold,
        min_consecutive=min_consecutive,
        cooldown_seconds=cooldown_seconds,
    )
    pipeline = ThreatPipeline([detector], alerter=alerter, min_confidence=0.0, fusion_mode="max")

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{source_path.stem}_timeline.csv"
    summary_path = out_dir / f"{source_path.stem}_summary.json"

    store = None
    if db_path is not None:
        from app.alert_store import SQLiteAlertStore

        store = SQLiteAlertStore(db_path)

    rows: list[dict[str, Any]] = []
    alerts: list[dict[str, Any]] = []
    for win_idx, seg in enumerate(segments):
        res = pipeline.process_segment(seg)
        out = res.outputs[0]
        row = {
            "window": win_idx,
            "start_s": round(seg.start, 3),
            "end_s": round(seg.end, 3),
            "fused_score": round(res.fused.score, 4),
            "mil_score": out.meta["mil_score"],
            "predicted_class": out.meta["predicted_class"],
            "confidence": round(out.confidence, 4),
            "alert": res.alert,
        }
        rows.append(row)
        if res.alert:
            alerts.append(row)
            if store is not None:
                store.add_alert(
                    source=source_path.name,
                    segment_start=seg.start,
                    segment_end=seg.end,
                    detector=out.name,
                    score=out.score,
                    confidence=out.confidence,
                    fused_score=res.fused.score,
                    status="new",
                    reviewer_note=f"predicted_class={out.meta['predicted_class']}",
                )

    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        fieldnames = [
            "window",
            "start_s",
            "end_s",
            "fused_score",
            "mil_score",
            "predicted_class",
            "confidence",
            "alert",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "source": source_path.name,
        "n_windows": len(rows),
        "n_alerts": len(alerts),
        "alerts": alerts,
        "csv_path": csv_path.as_posix(),
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Path to a video (.mp4/.avi) or cached feature file (.npy).")
    parser.add_argument("--bundle", type=Path, required=True, help="Path to saved ucf_bundle.pt.")
    parser.add_argument("--threshold", type=float, default=0.55)
    parser.add_argument("--min-consecutive", type=int, default=2)
    parser.add_argument("--cooldown-seconds", type=float, default=15.0)
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/ucf_demo"))
    parser.add_argument("--db", type=Path, default=None, help="Optional SQLite alerts DB (e.g. outputs/alerts.db).")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args(argv)

    summary = run_ucf_inference(
        source_path=args.source,
        bundle_path=args.bundle,
        threshold=args.threshold,
        min_consecutive=args.min_consecutive,
        cooldown_seconds=args.cooldown_seconds,
        out_dir=args.out_dir,
        device=args.device,
        db_path=args.db,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
