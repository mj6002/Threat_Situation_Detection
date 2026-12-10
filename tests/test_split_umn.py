"""Synthetic tests for scripts/split_umn.py."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np


def _write_three_scene_video(path: Path, fps: float = 10.0) -> None:
    width, height = 160, 120
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    assert writer.isOpened()
    try:
        f1 = np.full((height, width, 3), 20, dtype=np.uint8)
        f2 = np.full((height, width, 3), 220, dtype=np.uint8)
        f3 = np.full((height, width, 3), 100, dtype=np.uint8)
        for frame in (f1, f2, f3):
            for _ in range(20):
                writer.write(frame)
    finally:
        writer.release()


def _write_sustained_motion_plus_spike_video(path: Path, fps: float = 10.0) -> None:
    """Frames 0..24: sustained oscillating brightness (diff ~ 25 every frame); frame 45: hard cut spike."""
    width, height = 160, 120
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    assert writer.isOpened()
    try:
        # 0..24: steady oscillation (local median ~ 25 -> spike ratio ~ 1.0)
        for idx in range(25):
            val = 60 if idx % 2 == 0 else 85
            writer.write(np.full((height, width, 3), val, dtype=np.uint8))
        # 25..44: calm steady scene (diff ~ 2)
        for idx in range(20):
            val = 40 if idx % 2 == 0 else 42
            writer.write(np.full((height, width, 3), val, dtype=np.uint8))
        # 45..64: sudden jump to 180 (1-frame spike: diff ~ 138, local median ~ 2 -> ratio >> 4)
        for idx in range(20):
            val = 180 if idx % 2 == 0 else 182
            writer.write(np.full((height, width, 3), val, dtype=np.uint8))
    finally:
        writer.release()


def _count_frames(path: Path) -> int:
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened()
    count = 0
    try:
        while cap.read()[0]:
            count += 1
    finally:
        cap.release()
    return count


def test_split_umn_threshold_before_after_pairs_and_write(tmp_path: Path):
    video_path = tmp_path / "synthetic_umn.avi"
    thumbs_dir = tmp_path / "thumbs"
    clips_dir = tmp_path / "clips"
    _write_three_scene_video(video_path, fps=10.0)

    script = Path(__file__).resolve().parents[1] / "scripts" / "split_umn.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--video",
            str(video_path),
            "--threshold",
            "50.0",
            "--min-gap-seconds",
            "1.0",
            "--thumbs-dir",
            str(thumbs_dir),
            "--write",
            "--scenes",
            "1,2,2",
            "--out-dir",
            str(clips_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "cuts_detected=2" in proc.stdout

    thumb_files = sorted(thumbs_dir.glob("seq_*.png"))
    assert len(thumb_files) == 3
    # Side-by-side pair has width 2 * 160 = 320
    pair_img = cv2.imread(str(thumb_files[1]))
    assert pair_img is not None
    assert pair_img.shape[:2] == (120, 320)

    for clip in (clips_dir / "umn_s1_q01.avi", clips_dir / "umn_s2_q02.avi", clips_dir / "umn_s2_q03.avi"):
        assert clip.exists()
        assert _count_frames(clip) == 20


def test_split_umn_spike_mode_and_ranges_topk(tmp_path: Path):
    video_path = tmp_path / "motion_plus_spike.avi"
    thumbs_dir = tmp_path / "thumbs"
    _write_sustained_motion_plus_spike_video(video_path, fps=10.0)

    script = Path(__file__).resolve().parents[1] / "scripts" / "split_umn.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--video",
            str(video_path),
            "--mode",
            "spike",
            "--spike-window",
            "8",
            "--spike-ratio",
            "4.0",
            "--min-gap-seconds",
            "1.0",
            "--top-k",
            "2",
            "--ranges",
            "1-24,30-60",
            "--thumbs-dir",
            str(thumbs_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    # Sustained motion at 1..24 should NOT trigger a spike cut; frame 45 SHOULD
    assert "cuts_detected=1" in proc.stdout
    assert "frame=45" in proc.stdout
    assert "top-2 candidates in range 1-24" in proc.stdout
    assert "top-2 candidates in range 30-60" in proc.stdout

    cand_dir = thumbs_dir / "candidates"
    cand_files = sorted(cand_dir.glob("*.png"))
    assert len(cand_files) == 4
    cand_img = cv2.imread(str(cand_files[0]))
    assert cand_img is not None
    assert cand_img.shape[:2] == (120, 320)


def test_split_umn_explicit_cuts_sorts_and_validates(tmp_path: Path):
    video_path = tmp_path / "explicit.avi"
    thumbs_dir = tmp_path / "thumbs"
    clips_dir = tmp_path / "clips"
    _write_three_scene_video(video_path, fps=10.0)

    script = Path(__file__).resolve().parents[1] / "scripts" / "split_umn.py"
    # Pass unsorted explicit cuts "40,20" -> sorted to 20, 40
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--video",
            str(video_path),
            "--cuts",
            "40,20",
            "--thumbs-dir",
            str(thumbs_dir),
            "--write",
            "--scenes",
            "1,2,3",
            "--out-dir",
            str(clips_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "explicit --cuts" in proc.stdout
    assert (clips_dir / "umn_s1_q01.avi").exists()
    assert (clips_dir / "umn_s2_q02.avi").exists()
    assert (clips_dir / "umn_s3_q03.avi").exists()

    # Invalid out-of-range cut should fail cleanly
    bad = subprocess.run(
        [sys.executable, str(script), "--video", str(video_path), "--cuts", "999"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad.returncode != 0


def test_split_umn_auto_mode_recovers_empty_to_crowd_cut(tmp_path: Path):
    video_path = tmp_path / "auto_scene.avi"
    thumbs_dir = tmp_path / "thumbs"
    auto_dir = tmp_path / "auto"

    fps = 10.0
    width, height = 160, 120
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height))
    assert writer.isOpened()

    bg = np.full((height, width, 3), 100, dtype=np.uint8)
    # 0..34: empty background (35 frames)
    # 35..69: calm "crowd" (multiple bright blocks appearing instantly at frame 35)
    crowd_frame = bg.copy()
    cv2.rectangle(crowd_frame, (20, 20), (50, 70), (230, 230, 230), -1)
    cv2.rectangle(crowd_frame, (70, 30), (105, 85), (240, 240, 240), -1)
    cv2.rectangle(crowd_frame, (115, 25), (145, 80), (225, 225, 225), -1)
    try:
        for idx in range(70):
            writer.write(bg if idx < 35 else crowd_frame)
    finally:
        writer.release()

    script = Path(__file__).resolve().parents[1] / "scripts" / "split_umn.py"
    proc = subprocess.run(
        [
            sys.executable,
            str(script),
            "--video",
            str(video_path),
            "--mode",
            "auto",
            "--scene-layout",
            "0-end:2",
            "--auto-min-gap-seconds",
            "1.0",
            "--thumbs-dir",
            str(thumbs_dir),
            "--auto-dir",
            str(auto_dir),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "cuts_detected=1" in proc.stdout
    assert "frame=35" in proc.stdout
    assert (auto_dir / "auto_f000035.png").exists()
