"""Video inspection, local sample discovery, upload persistence, and telemetry overlays."""
from __future__ import annotations

import csv
import hashlib
import math
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from app.alert_store import detector_display_label

VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})
SUPPORTED_UPLOAD_TYPES: tuple[str, ...] = ("mp4", "avi", "mov", "mkv", "webm")


@dataclass(frozen=True)
class VideoMetadata:
    """Technical metadata read cleanly from a local video file."""

    path: Path
    name: str
    fps: float
    frame_count: int
    duration_s: float
    width: int
    height: int
    size_mb: float
    readable: bool
    error: str = ""


def inspect_video(video_path: str | Path) -> VideoMetadata:
    """Open ``video_path`` with OpenCV, verify readability, and release capture safely."""
    path = Path(video_path)
    if not path.exists() or not path.is_file():
        return VideoMetadata(
            path=path,
            name=path.name,
            fps=0.0,
            frame_count=0,
            duration_s=0.0,
            width=0,
            height=0,
            size_mb=0.0,
            readable=False,
            error=f"File does not exist: {path}",
        )

    size_mb = round(path.stat().st_size / (1024.0 * 1024.0), 3)
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            return VideoMetadata(
                path=path,
                name=path.name,
                fps=0.0,
                frame_count=0,
                duration_s=0.0,
                width=0,
                height=0,
                size_mb=size_mb,
                readable=False,
                error="OpenCV VideoCapture could not open this video format or codec.",
            )

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0))
        width = round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0))
        height = round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0))
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            return VideoMetadata(
                path=path,
                name=path.name,
                fps=fps,
                frame_count=frame_count,
                duration_s=0.0,
                width=width,
                height=height,
                size_mb=size_mb,
                readable=False,
                error="Video contains zero decodable frames.",
            )

        if width <= 0 or height <= 0:
            height, width = frame.shape[:2]
        effective_fps = fps if fps > 0.0 else 25.0
        duration_s = round(frame_count / effective_fps, 2) if frame_count > 0 else 0.0
        return VideoMetadata(
            path=path,
            name=path.name,
            fps=round(effective_fps, 2),
            frame_count=frame_count,
            duration_s=duration_s,
            width=width,
            height=height,
            size_mb=size_mb,
            readable=True,
        )
    finally:
        cap.release()


def save_uploaded_video(data: bytes, filename: str, temp_dir: Path | None = None) -> Path:
    """Persist uploaded video bytes cleanly to a content-hashed temp file."""
    base_dir = temp_dir or (Path(tempfile.gettempdir()) / "sentinel_vision_uploads")
    base_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(filename).name
    suffix = Path(safe_name).suffix.lower() or ".mp4"
    digest = hashlib.sha256(data).hexdigest()[:12]
    target = base_dir / f"{Path(safe_name).stem}_{digest}{suffix}"
    if not target.exists() or target.stat().st_size != len(data):
        target.write_bytes(data)
    return target


def list_local_sample_videos(repo_root: Path) -> list[dict[str, Any]]:
    """Discover genuine sample videos present on disk without inventing missing entries."""
    samples: list[dict[str, Any]] = []

    umn_dir = repo_root / "data" / "raw" / "umn" / "clips"
    if umn_dir.exists():
        for clip in sorted(umn_dir.glob("*.avi")):
            samples.append(
                {
                    "group": "UMN Crowd Activity",
                    "label": f"[UMN] {clip.name}",
                    "path": clip,
                    "source_rel": clip.relative_to(repo_root).as_posix(),
                    "notes": "Staged crowd panic clip",
                }
            )

    manifest_csv = repo_root / "data" / "manifests" / "ucf_crime_manifest.csv"
    if manifest_csv.exists():
        with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                if str(row.get("readable", "")).strip().lower() != "true":
                    continue
                rel = str(row.get("path", "")).strip()
                p = repo_root / rel
                if p.exists():
                    cls = str(row.get("class", "UCF-Crime")).strip()
                    dur = str(row.get("duration_s", "")).strip()
                    samples.append(
                        {
                            "group": f"UCF-Crime ({cls})",
                            "label": f"[UCF / {cls}] {p.name} ({dur}s)",
                            "path": p,
                            "source_rel": rel,
                            "notes": f"Team Drive sample ({cls})",
                        }
                    )

    normal_dir = repo_root / "data" / "raw" / "normal"
    if normal_dir.exists():
        for clip in sorted(normal_dir.iterdir()):
            if clip.is_file() and clip.suffix.lower() in VIDEO_EXTENSIONS:
                samples.append(
                    {
                        "group": "Normal Footage",
                        "label": f"[Normal] {clip.name}",
                        "path": clip,
                        "source_rel": clip.relative_to(repo_root).as_posix(),
                        "notes": "Non-threat baseline clip",
                    }
                )

    return samples


def compute_motion_heatmap_bgr(prev_bgr: np.ndarray | None, curr_bgr: np.ndarray) -> np.ndarray | None:
    """Compute a subtle cyan-blue motion-intensity blend over ``curr_bgr``."""
    if prev_bgr is None or prev_bgr.shape != curr_bgr.shape or curr_bgr.size == 0:
        return None
    prev_gray = cv2.cvtColor(prev_bgr, cv2.COLOR_BGR2GRAY)
    curr_gray = cv2.cvtColor(curr_bgr, cv2.COLOR_BGR2GRAY)
    diff = cv2.GaussianBlur(cv2.absdiff(curr_gray, prev_gray), (7, 7), 0)
    mask = np.clip((diff.astype(np.float32) - 8.0) * 6.0, 0.0, 255.0).astype(np.uint8)
    heat = np.zeros_like(curr_bgr)
    heat[:, :, 0] = mask  # B
    heat[:, :, 1] = np.clip(mask.astype(np.int32) * 211 // 255, 0, 255).astype(np.uint8)  # G (cyan tint)
    return cv2.addWeighted(curr_bgr, 0.78, heat, 0.45, 0.0)


def _draw_tracks_if_present(
    canvas: np.ndarray,
    tracks: Mapping[Any, Sequence[tuple[float, float, float, float, float]]] | None,
    timestamp: float,
) -> None:
    if not isinstance(tracks, Mapping) or not tracks:
        return
    for tid, pts in tracks.items():
        if not pts:
            continue
        nearest = min(pts, key=lambda p: abs(float(p[0]) - timestamp))
        if abs(float(nearest[0]) - timestamp) > 0.6:
            continue
        x1, y1, x2, y2 = (round(float(nearest[i])) for i in range(1, 5))
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (238, 211, 34), 2)  # cyan #22D3EE in BGR
        cv2.putText(
            canvas,
            f"ID #{tid}",
            (x1, max(16, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (238, 211, 34),
            1,
            cv2.LINE_AA,
        )


def _draw_poses_if_present(canvas: np.ndarray, poses: Any, timestamp: float) -> None:
    if not isinstance(poses, Mapping) or not poses:
        return
    for pts in poses.values():
        if not pts:
            continue
        nearest = min(pts, key=lambda p: abs(float(p[0]) - timestamp))
        if abs(float(nearest[0]) - timestamp) > 0.6 or len(nearest) < 2:
            continue
        keypoints = nearest[1]
        for kp in keypoints:
            if len(kp) >= 2 and all(math.isfinite(float(v)) for v in kp[:2]):
                cv2.circle(canvas, (round(float(kp[0])), round(float(kp[1]))), 3, (94, 197, 34), -1)


def draw_sentinel_frame_overlay(
    frame_bgr: np.ndarray,
    *,
    timestamp: float,
    fused_score: float,
    confidence: float,
    detector_scores: Mapping[str, float],
    alert: bool,
    alert_threshold: float,
    history: Sequence[float],
    tracks: Any = None,
    poses: Any = None,
    prev_frame_bgr: np.ndarray | None = None,
    show_motion_overlay: bool = False,
) -> np.ndarray:
    """Render Sentinel Vision dark telemetry overlay onto ``frame_bgr``."""
    base = frame_bgr
    if show_motion_overlay:
        blended = compute_motion_heatmap_bgr(prev_frame_bgr, frame_bgr)
        if blended is not None:
            base = blended

    canvas = base.copy()
    _draw_tracks_if_present(canvas, tracks, timestamp)
    _draw_poses_if_present(canvas, poses, timestamp)

    h, w = canvas.shape[:2]
    bar_h = max(44, min(64, int(h * 0.16)))
    top = canvas.copy()
    bar_bg = (30, 24, 120) if alert else (32, 17, 11)  # #0B1120 dark slate in BGR
    cv2.rectangle(top, (0, 0), (w, bar_h), bar_bg, thickness=-1)
    cv2.addWeighted(top, 0.82, canvas, 0.18, 0.0, canvas)
    cv2.line(canvas, (0, bar_h), (w, bar_h), (77, 52, 36), 1)

    font_scale = max(0.36, min(0.56, w / 720.0))
    det_text = "  ".join(f"{detector_display_label(k)}:{v:.2f}" for k, v in sorted(detector_scores.items()))
    cv2.putText(
        canvas,
        f"SENTINEL VISION | t={timestamp:5.2f}s | Risk={fused_score:.2f} | Conf={confidence:.2f}",
        (10, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale,
        (249, 245, 241),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        det_text or "No active detector outputs",
        (10, bar_h - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        font_scale * 0.88,
        (238, 211, 34),
        1,
        cv2.LINE_AA,
    )

    if alert:
        badge_w = max(84, int(w * 0.22))
        cv2.rectangle(canvas, (w - badge_w - 8, 6), (w - 8, bar_h - 6), (68, 68, 239), thickness=-1)
        cv2.putText(
            canvas,
            "ALERT",
            (w - badge_w + 10, bar_h // 2 + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale * 1.1,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    sp_w = min(140, max(84, int(w * 0.30)))
    sp_h = min(56, max(34, int(h * 0.20)))
    if w > sp_w + 20 and h > bar_h + sp_h + 20:
        x0 = w - sp_w - 10
        y0 = h - sp_h - 10
        box = canvas.copy()
        cv2.rectangle(box, (x0, y0), (x0 + sp_w, y0 + sp_h), (26, 14, 8), thickness=-1)
        cv2.addWeighted(box, 0.78, canvas, 0.22, 0.0, canvas)
        cv2.rectangle(canvas, (x0, y0), (x0 + sp_w, y0 + sp_h), (77, 52, 36), 1)
        th_y = y0 + sp_h - int(max(0.0, min(1.0, alert_threshold)) * (sp_h - 6)) - 3
        cv2.line(canvas, (x0 + 2, th_y), (x0 + sp_w - 2, th_y), (11, 158, 245), 1)

        vals = list(history[-max(2, sp_w // 4) :])
        if len(vals) >= 2:
            pts = [
                (
                    x0 + 4 + int((sp_w - 8) * (i / max(1, len(vals) - 1))),
                    y0 + sp_h - 3 - int(max(0.0, min(1.0, float(v))) * (sp_h - 6)),
                )
                for i, v in enumerate(vals)
            ]
            cv2.polylines(canvas, [np.asarray(pts, dtype=np.int32)], False, (246, 130, 59), 2, cv2.LINE_AA)

    return canvas

