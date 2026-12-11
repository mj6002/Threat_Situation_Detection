"""Unit tests for UCF-Crime manifest building and manifest-based scrubbing."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np
from scripts.fetch_drive_data import (
    DEFAULT_SAMPLE_PLAN,
    MANIFEST_FIELDNAMES,
    _is_access_or_quota_error,
    build_ucf_manifest,
)
from scripts.scrub_video import main as scrub_main


def _write_synthetic_video(path: Path, num_frames: int = 12, fps: float = 10.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (64, 48))
    if not writer.isOpened():
        raise RuntimeError(f"Could not open VideoWriter at {path}")
    try:
        for i in range(num_frames):
            frame = np.full((48, 64, 3), (i * 15) % 255, dtype=np.uint8)
            writer.write(frame)
    finally:
        writer.release()


def test_build_ucf_manifest_synthetic_and_corrupt(tmp_path: Path) -> None:
    """Verify manifest builder reads valid video metadata and flags corrupt files."""
    raw_root = tmp_path / "data" / "raw" / "ucf_crime"
    valid_clip = raw_root / "Fighting" / "sample_fight.avi"
    _write_synthetic_video(valid_clip, num_frames=12, fps=10.0)

    corrupt_clip = raw_root / "Abuse" / "broken.mp4"
    corrupt_clip.parent.mkdir(parents=True, exist_ok=True)
    corrupt_clip.write_bytes(b"not a valid mp4 stream")

    out_csv = tmp_path / "data" / "manifests" / "ucf_crime_manifest.csv"
    rows = build_ucf_manifest(raw_root, out_csv, repo_root=tmp_path)

    assert len(rows) == 2
    assert out_csv.exists()

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == MANIFEST_FIELDNAMES
        csv_rows = list(reader)

    by_class = {r["class"]: r for r in csv_rows}
    fight = by_class["Fighting"]
    assert fight["path"] == "data/raw/ucf_crime/Fighting/sample_fight.avi"
    assert fight["readable"] == "True"
    assert int(fight["frames"]) == 12
    assert float(fight["fps"]) == 10.0
    assert int(fight["width"]) == 64
    assert int(fight["height"]) == 48
    assert float(fight["duration_s"]) == 1.2
    assert float(fight["size_mb"]) > 0.0

    abuse = by_class["Abuse"]
    assert abuse["path"] == "data/raw/ucf_crime/Abuse/broken.mp4"
    assert abuse["readable"] == "False"


def test_scrub_video_manifest_mode(tmp_path: Path) -> None:
    """Verify scrub_video --manifest skips unreadable entries and writes contact sheets."""
    raw_root = tmp_path / "data" / "raw" / "ucf_crime"
    valid_clip = raw_root / "Assault" / "assault_sample.avi"
    _write_synthetic_video(valid_clip, num_frames=10, fps=10.0)

    manifest_csv = tmp_path / "manifest.csv"
    with manifest_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        writer.writerow(
            {
                "path": str(valid_clip),
                "class": "Assault",
                "size_mb": 0.05,
                "fps": 10.0,
                "frames": 10,
                "duration_s": 1.0,
                "width": 64,
                "height": 48,
                "readable": True,
            }
        )
        writer.writerow(
            {
                "path": str(raw_root / "Assault" / "missing.mp4"),
                "class": "Assault",
                "size_mb": 0.0,
                "fps": 0.0,
                "frames": 0,
                "duration_s": 0.0,
                "width": 0,
                "height": 0,
                "readable": False,
            }
        )

    out_dir = tmp_path / "scrub_out"
    rc = scrub_main(["--manifest", str(manifest_csv), "--out-dir", str(out_dir), "--step-seconds", "0.5"])
    assert rc == 0
    assert (out_dir / "assault_sample.png").exists()


def test_default_sample_plan_and_error_detector() -> None:
    """Check default sample plan counts and access/quota error marker matching."""
    assert DEFAULT_SAMPLE_PLAN == {
        "Fighting": 5,
        "Assault": 5,
        "Abuse": 5,
        "RoadAccidents": 2,
    }
    assert _is_access_or_quota_error("Cannot retrieve the public link of the file.")
    assert _is_access_or_quota_error("HTTP 403 Forbidden: Too many users")
    assert not _is_access_or_quota_error("Temporary socket timeout")

