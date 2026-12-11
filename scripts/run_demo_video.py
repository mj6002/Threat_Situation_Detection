#!/usr/bin/env python3
"""Render an annotated demo MP4 (H.264), timeline plot, CSV, and AlertStore log for a video."""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from app.alert_store import detector_display_label, open_alert_store
from app.runner import (
    apply_crowd_override_dict,
    build_available_pipeline,
    iter_source_segments,
    load_config,
    load_tracks_for_source,
    log_alert_if_triggered,
    reset_pipeline,
)


def reencode_to_h264(raw_mp4: Path, final_mp4: Path) -> bool:
    """Re-encode an OpenCV mp4v video to browser/Streamlit-playable H.264 using imageio-ffmpeg."""
    try:
        import imageio_ffmpeg
    except ImportError:
        raw_mp4.replace(final_mp4)
        return False

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe,
        "-y",
        "-i",
        str(raw_mp4),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-vf",
        "scale=trunc(iw/2)*2:trunc(ih/2)*2",
        "-movflags",
        "+faststart",
        str(final_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode == 0 and final_mp4.exists() and final_mp4.stat().st_size > 0:
        raw_mp4.unlink(missing_ok=True)
        return True

    raw_mp4.replace(final_mp4)
    return False


def draw_frame_overlay(
    frame_bgr: np.ndarray,
    *,
    timestamp: float,
    detector_scores: dict[str, float],
    confidence: float,
    fused_score: float,
    alert: bool,
    history: list[float],
    alert_threshold: float = 0.6,
) -> np.ndarray:
    """Draw a clean top metrics bar, red ALERT banner if active, and bottom-right sparkline."""
    canvas = frame_bgr.copy()
    h, w = canvas.shape[:2]

    # Top bar
    bar_h = max(46, min(68, int(h * 0.16)))
    overlay = canvas.copy()
    bg_color = (20, 20, 150) if alert else (25, 25, 25)
    cv2.rectangle(overlay, (0, 0), (w, bar_h), bg_color, thickness=-1)
    cv2.addWeighted(overlay, 0.78, canvas, 0.22, 0.0, canvas)

    det_parts = [f"{detector_display_label(k)}:{v:.2f}" for k, v in sorted(detector_scores.items())]
    line1 = f"t={timestamp:5.2f}s | Fused={fused_score:.2f} | Conf={confidence:.2f}"
    line2 = " ".join(det_parts) if det_parts else "No active detectors"
    font_scale = max(0.38, min(0.60, w / 680.0))
    cv2.putText(canvas, line1, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, line2, (8, bar_h - 10), cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.9, (210, 235, 255), 1, cv2.LINE_AA)

    if alert:
        badge_w = max(84, int(w * 0.24))
        cv2.rectangle(canvas, (w - badge_w - 6, 6), (w - 6, bar_h - 6), (0, 0, 230), thickness=-1)
        cv2.putText(
            canvas,
            "ALERT",
            (w - badge_w + 8, bar_h // 2 + 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 1.15,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    # Corner sparkline (bottom-right)
    sp_w = min(130, max(80, int(w * 0.32)))
    sp_h = min(56, max(36, int(h * 0.20)))
    if w > sp_w + 16 and h > bar_h + sp_h + 16:
        x0 = w - sp_w - 8
        y0 = h - sp_h - 8
        box = canvas.copy()
        cv2.rectangle(box, (x0, y0), (x0 + sp_w, y0 + sp_h), (18, 18, 18), thickness=-1)
        cv2.addWeighted(box, 0.72, canvas, 0.28, 0.0, canvas)
        cv2.rectangle(canvas, (x0, y0), (x0 + sp_w, y0 + sp_h), (110, 110, 110), thickness=1)

        th_y = y0 + sp_h - int(max(0.0, min(1.0, alert_threshold)) * (sp_h - 6)) - 3
        cv2.line(canvas, (x0 + 2, th_y), (x0 + sp_w - 2, th_y), (0, 165, 255), 1)

        vals = history[-max(2, sp_w // 4) :]
        if len(vals) >= 2:
            pts = []
            for i, val in enumerate(vals):
                px = x0 + 4 + int((sp_w - 8) * (i / max(1, len(vals) - 1)))
                py = y0 + sp_h - 3 - int(max(0.0, min(1.0, val)) * (sp_h - 6))
                pts.append((px, py))
            cv2.polylines(canvas, [np.asarray(pts, dtype=np.int32)], False, (0, 230, 120), 2, cv2.LINE_AA)

    return canvas


def _save_timeline_plot(
    rows: list[dict[str, Any]],
    out_png: Path,
    threshold: float,
    title: str,
) -> None:
    if not rows:
        return
    times = [float(r["end"]) for r in rows]
    fused = [float(r["fused_score"]) for r in rows]
    crowd = [float(r.get("crowd_score", 0.0)) for r in rows]
    alert_t = [float(r["end"]) for r in rows if r["alert"]]
    alert_v = [float(r["fused_score"]) for r in rows if r["alert"]]

    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(times, fused, label="Fused score", linewidth=2.0, color="#1f77b4")
    ax.plot(times, crowd, label="Crowd score", linewidth=1.3, linestyle="--", color="#ff7f0e")
    ax.axhline(threshold, color="#d62728", linestyle=":", linewidth=1.2, label=f"Alert threshold ({threshold:.2f})")
    if alert_t:
        ax.scatter(alert_t, alert_v, color="#d62728", s=45, zorder=5, label="ALERT")
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=120)
    plt.close(fig)


def run_demo_for_video(
    video_path: Path,
    *,
    config: dict[str, Any],
    hop: float | None = None,
    out_dir: Path = Path("outputs/demo"),
    store_backend: str = "sqlite",
    store_path: Path | None = None,
) -> dict[str, Any]:
    """Process ``video_path`` and write annotated MP4, CSV, PNG plot, and alerts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = video_path.stem
    csv_path = out_dir / f"{stem}.csv"
    png_path = out_dir / f"{stem}_plot.png"
    raw_mp4 = out_dir / f"{stem}_raw_tmp.mp4"
    final_mp4 = out_dir / f"{stem}_annotated.mp4"

    pipeline, statuses = build_available_pipeline(config)
    reset_pipeline(pipeline)
    app_cfg = config.get("app", {})
    tracks_dir = Path(app_cfg.get("tracks_dir", "data/processed/tracks"))
    cached_tracks = load_tracks_for_source(video_path, tracks_dir)
    alert_threshold = float(config["alerts"]["threshold"])

    store = None
    if store_backend != "none":
        if store_backend == "sqlite":
            db_target = store_path or Path(app_cfg.get("db_path", "outputs/alerts.db"))
            store = open_alert_store("sqlite", db_path=db_target)
        else:
            csv_target = store_path or Path(app_cfg.get("csv_path", "outputs/alerts.csv"))
            store = open_alert_store("csv", csv_path=csv_target)

    # Inspect video FPS/dimensions for VideoWriter
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video file: {video_path}")
    fps_raw = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    cap.release()
    out_fps = 2.0 if hop is None or hop <= 0 else max(1.0, round(1.0 / hop, 2))
    if fps_raw > 0.0 and hop == 0:
        out_fps = min(15.0, fps_raw)

    rows: list[dict[str, Any]] = []
    history: list[float] = []
    writer: cv2.VideoWriter | None = None
    alert_count = 0
    first_alert_time: float | None = None
    max_crowd = 0.0
    max_fused = 0.0

    try:
        for segment in iter_source_segments(video_path, config, hop_seconds=hop, cached_tracks=cached_tracks):
            result = pipeline.process_segment(segment)
            det_scores = {o.name: float(o.score) for o in result.outputs}
            det_confs = {o.name: float(o.confidence) for o in result.outputs}
            crowd_score = det_scores.get("crowd", 0.0)
            risk_score = det_scores.get("harassment_risk", 0.0)
            violence_score = det_scores.get("violence", 0.0)
            max_crowd = max(max_crowd, crowd_score)
            max_fused = max(max_fused, float(result.fused.score))
            history.append(float(result.fused.score))

            if result.alert:
                alert_count += 1
                if first_alert_time is None:
                    first_alert_time = result.timestamp
                if store is not None:
                    log_alert_if_triggered(store, video_path.as_posix(), segment, result)

            rows.append(
                {
                    "start": round(segment.start, 3),
                    "end": round(segment.end, 3),
                    "crowd_score": round(crowd_score, 4),
                    "harassment_risk_score": round(risk_score, 4),
                    "violence_score": round(violence_score, 4),
                    "confidence": round(max(det_confs.values(), default=0.0), 4),
                    "fused_score": round(float(result.fused.score), 4),
                    "uncertain": bool(result.fused.uncertain),
                    "alert": bool(result.alert),
                }
            )

            frame = segment.frames[-1] if segment.frames else None
            if frame is not None and isinstance(frame, np.ndarray) and frame.size > 0:
                if writer is None:
                    fh, fw = frame.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(raw_mp4), fourcc, out_fps, (fw, fh))
                annotated = draw_frame_overlay(
                    frame,
                    timestamp=result.timestamp,
                    detector_scores=det_scores,
                    confidence=max(det_confs.values(), default=0.0),
                    fused_score=float(result.fused.score),
                    alert=bool(result.alert),
                    history=history,
                    alert_threshold=alert_threshold,
                )
                writer.write(annotated)
    finally:
        if writer is not None:
            writer.release()

    h264_ok = False
    if raw_mp4.exists():
        h264_ok = reencode_to_h264(raw_mp4, final_mp4)

    fieldnames = [
        "start",
        "end",
        "crowd_score",
        "harassment_risk_score",
        "violence_score",
        "confidence",
        "fused_score",
        "uncertain",
        "alert",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        csv_writer = csv.DictWriter(fh, fieldnames=fieldnames)
        csv_writer.writeheader()
        csv_writer.writerows(rows)

    _save_timeline_plot(rows, png_path, alert_threshold, f"Pipeline Output: {video_path.name}")

    return {
        "video": video_path.as_posix(),
        "segments": len(rows),
        "alerts": alert_count,
        "first_alert_s": first_alert_time,
        "max_crowd": round(max_crowd, 4),
        "max_fused": round(max_fused, 4),
        "csv_path": csv_path,
        "plot_path": png_path,
        "video_path": final_mp4 if final_mp4.exists() else None,
        "h264_reencoded": h264_ok,
        "active_detectors": [s.name for s in statuses if s.active],
    }


def _collect_sample_videos() -> list[Path]:
    videos: list[Path] = []
    ucf_root = Path("data/raw/ucf_crime")
    if ucf_root.exists():
        videos.extend(sorted(ucf_root.rglob("*.mp4")))
    for name in ("umn_s1_q01.avi", "umn_s3_q09.avi"):
        p = Path("data/raw/umn/clips") / name
        if p.exists():
            videos.append(p)
    return videos


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for annotated video generation."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, default=None, help="Single input video path")
    parser.add_argument("--all-samples", action="store_true", help="Run over all UCF-Crime samples + 2 UMN clips")
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"), help="Config YAML path")
    parser.add_argument("--crowd-override-yaml", type=Path, default=None, help="Optional calibrated crowd YAML override")
    parser.add_argument("--hop", type=float, default=None, help="Sliding hop in seconds (default: crowd.eval_hop_s)")
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/demo"), help="Output directory")
    parser.add_argument("--store", choices=("sqlite", "csv", "none"), default="sqlite", help="Alert store backend")
    parser.add_argument("--store-path", type=Path, default=None, help="Optional custom DB or CSV store path")
    args = parser.parse_args(argv)

    if not args.all_samples and args.video is None:
        raise ValueError("Provide either --video PATH or --all-samples")

    cfg = load_config(args.config)
    if args.crowd_override_yaml is not None:
        cfg = apply_crowd_override_dict(cfg, args.crowd_override_yaml)

    targets = _collect_sample_videos() if args.all_samples else [args.video]
    if not targets:
        print("No sample videos found to process.", file=sys.stderr)
        return 1

    for clip in targets:
        summary = run_demo_for_video(
            clip,
            config=cfg,
            hop=args.hop,
            out_dir=args.out_dir,
            store_backend=args.store,
            store_path=args.store_path,
        )
        print(
            f"{Path(summary['video']).name:<28} | segs={summary['segments']:>3} | "
            f"max_crowd={summary['max_crowd']:.3f} | alerts={summary['alerts']} | "
            f"first_alert={summary['first_alert_s']} | h264={summary['h264_reencoded']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

