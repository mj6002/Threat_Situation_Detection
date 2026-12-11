#!/usr/bin/env python3
"""Health-check utility for environment, config, data, models, and outputs."""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))


def _row(check: str, status: str, detail: str, hint: str = "") -> dict[str, str]:
    return {"check": check, "status": status, "detail": detail, "hint": hint}


def run_all_checks(repo_root: Path = _REPO_ROOT) -> list[dict[str, str]]:
    """Run minimal Phase 5 environment, config, data, and model health checks."""
    rows: list[dict[str, str]] = []

    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    status_py = "PASS" if (sys.version_info.major, sys.version_info.minor) >= (3, 11) else "WARN"
    hint_py = "" if status_py == "PASS" else "Recommended Python 3.11+"
    rows.append(_row("Python version", status_py, f"Python {py_ver}", hint_py))

    missing_core: list[str] = []
    for mod in ("cv2", "numpy", "sklearn", "yaml", "pandas", "streamlit"):
        try:
            importlib.import_module(mod)
        except ImportError:
            missing_core.append(mod)
    if not missing_core:
        rows.append(_row("Core imports", "PASS", "cv2, numpy, sklearn, yaml, pandas, streamlit ok"))
    else:
        rows.append(
            _row(
                "Core imports",
                "FAIL",
                f"Missing: {', '.join(missing_core)}",
                "Run: pip install -r requirements.txt",
            )
        )

    try:
        importlib.import_module("imageio_ffmpeg")
        rows.append(_row("H.264 helper (imageio-ffmpeg)", "PASS", "imageio_ffmpeg importable"))
    except ImportError:
        rows.append(
            _row(
                "H.264 helper (imageio-ffmpeg)",
                "WARN",
                "imageio_ffmpeg missing (browser video re-encode unavailable)",
                "Run: pip install imageio-ffmpeg",
            )
        )

    try:
        importlib.import_module("gdown")
        rows.append(_row("Drive fetcher (gdown)", "PASS", "gdown importable"))
    except ImportError:
        rows.append(
            _row(
                "Drive fetcher (gdown)",
                "WARN",
                "gdown not installed",
                "Run: pip install -r requirements-dev.txt",
            )
        )

    cfg_path = repo_root / "configs" / "default.yaml"
    required_sections = ("sampling", "fusion", "alerts", "crowd", "harassment_risk", "app")
    if not cfg_path.exists():
        rows.append(_row("Config file", "FAIL", f"Missing {cfg_path}", "Restore configs/default.yaml"))
    else:
        cfg: dict[str, Any] = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
        missing_sec = [s for s in required_sections if s not in cfg]
        if missing_sec:
            rows.append(
                _row(
                    "Config sections",
                    "FAIL",
                    f"Missing keys: {', '.join(missing_sec)}",
                    "Check configs/default.yaml",
                )
            )
        else:
            rows.append(_row("Config sections", "PASS", ", ".join(required_sections)))

    umn_clips = list((repo_root / "data" / "raw" / "umn" / "clips").glob("*.avi"))
    events_csv = repo_root / "data" / "labels" / "umn_events.csv"
    if len(umn_clips) >= 11 and events_csv.exists():
        rows.append(_row("UMN clips & events", "PASS", f"{len(umn_clips)} clips + umn_events.csv"))
    else:
        rows.append(
            _row(
                "UMN clips & events",
                "WARN",
                f"Found {len(umn_clips)} UMN clips, events_exists={events_csv.exists()}",
                "Run scripts/split_umn.py or verify data/labels/umn_events.csv",
            )
        )

    manifest_csv = repo_root / "data" / "manifests" / "ucf_crime_manifest.csv"
    if manifest_csv.exists():
        with manifest_csv.open("r", encoding="utf-8", newline="") as fh:
            m_rows = list(csv.DictReader(fh))
        readable_n = sum(1 for r in m_rows if str(r.get("readable", "")).lower() == "true")
        rows.append(
            _row(
                "UCF-Crime manifest",
                "PASS" if readable_n > 0 else "WARN",
                f"{readable_n}/{len(m_rows)} readable samples indexed",
                "" if readable_n > 0 else "Run scripts/fetch_drive_data.py",
            )
        )
    else:
        rows.append(
            _row(
                "UCF-Crime manifest",
                "WARN",
                "Manifest missing",
                "Run: python scripts/fetch_drive_data.py",
            )
        )

    normal_dir = repo_root / "data" / "raw" / "normal"
    normal_videos = [
        p
        for p in (normal_dir.glob("*") if normal_dir.exists() else [])
        if p.is_file() and p.suffix.lower() in {".mp4", ".avi", ".mov", ".mkv"}
    ]
    if normal_videos:
        rows.append(_row("Normal footage", "PASS", f"{len(normal_videos)} normal clips available"))
    else:
        rows.append(
            _row(
                "Normal footage",
                "WARN",
                "data/raw/normal/ is empty (missing negative clips)",
                "Add UCF Normal_Videos, RLVS NonViolence, or consented normal clips",
            )
        )

    tracks_dir = repo_root / "data" / "processed" / "tracks"
    track_files = list(tracks_dir.glob("*.json")) if tracks_dir.exists() else []
    if track_files:
        rows.append(_row("Exported tracks cache", "PASS", f"{len(track_files)} track JSON files"))
    else:
        rows.append(
            _row(
                "Exported tracks cache",
                "WARN",
                "No exported tracks in data/processed/tracks/",
                "Risk-pattern works on synthetic fixtures until Owner A tracking exports tracks",
            )
        )

    violence_model = repo_root / "models" / "violence_lr.joblib"
    if violence_model.exists():
        rows.append(_row("Violence model", "PASS", "models/violence_lr.joblib present"))
    else:
        rows.append(
            _row(
                "Violence model",
                "WARN",
                "models/violence_lr.joblib missing",
                "Waiting for Owner A Phase V violence model",
            )
        )

    alerts_db = repo_root / "outputs" / "alerts.db"
    rows.append(
        _row(
            "Alert log DB",
            "PASS" if alerts_db.exists() else "WARN",
            str(alerts_db.relative_to(repo_root)) if alerts_db.exists() else "No alerts logged yet",
            "" if alerts_db.exists() else "Run Monitor page or scripts/run_demo_video.py",
        )
    )

    return rows


def main(argv: list[str] | None = None) -> int:
    """Print PASS / WARN / FAIL table and exit non-zero on any FAIL."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Output JSON instead of table")
    args = parser.parse_args(argv)

    rows = run_all_checks()
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(f"{'Check':<30} | {'Status':<6} | {'Detail':<52} | {'Hint'}")
        print("-" * 125)
        for r in rows:
            print(f"{r['check']:<30} | {r['status']:<6} | {r['detail']:<52} | {r['hint']}")

    has_fail = any(r["status"] == "FAIL" for r in rows)
    return 1 if has_fail else 0


if __name__ == "__main__":
    raise SystemExit(main())

