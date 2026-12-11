"""Shared Streamlit helpers, path bootstrapping, and privacy image utilities."""
from __future__ import annotations

import csv
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"


def ensure_repo_paths() -> None:
    """Ensure repo root and ``src/`` are on ``sys.path`` inside Streamlit pages."""
    for path_str in (str(REPO_ROOT), str(SRC_DIR)):
        if path_str not in sys.path:
            sys.path.insert(0, path_str)


ensure_repo_paths()

from app.alert_store import SQLiteAlertStore
from app.runner import DetectorStatus, load_config


def get_app_config() -> dict[str, Any]:
    """Load YAML config from ``configs/default.yaml``."""
    return load_config(REPO_ROOT / "configs" / "default.yaml")


def get_sqlite_store(cfg: dict[str, Any] | None = None) -> SQLiteAlertStore:
    """Open the configured SQLite alert store."""
    resolved = cfg if cfg is not None else get_app_config()
    rel = Path(resolved.get("app", {}).get("db_path", "outputs/alerts.db"))
    full = rel if rel.is_absolute() else REPO_ROOT / rel
    return SQLiteAlertStore(full)


def list_ucf_manifest_clips() -> list[tuple[str, Path]]:
    """Return ``[(label, path), ...]`` for readable clips listed in the UCF manifest."""
    manifest = REPO_ROOT / "data" / "manifests" / "ucf_crime_manifest.csv"
    if not manifest.exists():
        return []
    out: list[tuple[str, Path]] = []
    with manifest.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if str(row.get("readable", "")).lower() != "true":
                continue
            rel = str(row.get("path", "")).strip()
            p = REPO_ROOT / rel
            if p.exists():
                cls = str(row.get("class", "UCF"))
                dur = str(row.get("duration_s", ""))
                label = f"[{cls}] {p.name} ({dur}s)"
                out.append((label, p))
    return out


def list_umn_clips() -> list[tuple[str, Path]]:
    """Return ``[(label, path), ...]`` for UMN clips."""
    clip_dir = REPO_ROOT / "data" / "raw" / "umn" / "clips"
    if not clip_dir.exists():
        return []
    return [(p.name, p) for p in sorted(clip_dir.glob("*.avi"))]


def list_normal_clips() -> list[tuple[str, Path]]:
    """Return ``[(label, path), ...]`` for optional local normal footage."""
    normal_dir = REPO_ROOT / "data" / "raw" / "normal"
    if not normal_dir.exists():
        return []
    exts = {".mp4", ".avi", ".mov", ".mkv"}
    return [(p.name, p) for p in sorted(normal_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts]


def detector_status_rows(statuses: list[DetectorStatus]) -> list[dict[str, str]]:
    """Convert ``DetectorStatus`` list into table-ready UI rows."""
    return [
        {
            "Detector": s.label,
            "Contract Key": s.name,
            "State": "Active" if s.active else "Inactive",
            "Reason": s.reason,
        }
        for s in statuses
    ]


def blur_image_for_privacy(image_path: Path, max_width: int = 420) -> np.ndarray | None:
    """Load an image, resize to thumbnail width, and apply heavy Gaussian blur (RGB)."""
    img_bgr = cv2.imread(str(image_path))
    if img_bgr is None or img_bgr.size == 0:
        return None
    h, w = img_bgr.shape[:2]
    if w > max_width:
        scale = max_width / float(w)
        img_bgr = cv2.resize(img_bgr, (max_width, max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
    blurred_bgr = cv2.GaussianBlur(img_bgr, (35, 35), sigmaX=12.0)
    return cv2.cvtColor(blurred_bgr, cv2.COLOR_BGR2RGB)

