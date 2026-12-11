import json

import numpy as np
import pytest

from threat_detection.features.extract import (
    CLIPS_PER_WINDOW,
    FEATURE_DIM,
    FRAMES_PER_CLIP,
    VideoItem,
    compute_clip_indices,
    discover_videos,
    is_extracted,
    l2_normalize,
    sample_window_clips,
    scan_summary,
)


def test_l2_normalize_produces_unit_float32_rows():
    raw = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float64)
    normed = l2_normalize(raw)
    assert normed.dtype == np.float32
    assert np.isclose(np.linalg.norm(normed[0]), 1.0, atol=1e-6)
    assert np.allclose(normed[1], 0.0)


def test_compute_clip_indices_shape_and_bounds():
    idx_90 = compute_clip_indices(90)
    assert idx_90.shape == (CLIPS_PER_WINDOW, FRAMES_PER_CLIP)
    assert idx_90.min() >= 0 and idx_90.max() < 90
    # Short low-fps window still produces valid clamped indices
    idx_10 = compute_clip_indices(10)
    assert idx_10.shape == (CLIPS_PER_WINDOW, FRAMES_PER_CLIP)
    assert idx_10.min() >= 0 and idx_10.max() < 10


def test_sample_window_clips_shape_and_dtype():
    frames = [np.zeros((112, 112, 3), dtype=np.uint8) for _ in range(90)]
    clips = sample_window_clips(frames)
    assert clips.shape == (CLIPS_PER_WINDOW, 3, FRAMES_PER_CLIP, 112, 112)
    assert clips.dtype == np.float32


def test_discover_and_is_extracted_roundtrip(tmp_path):
    ucf = tmp_path / "ucf"
    feat = tmp_path / "features"
    (ucf / "Abuse").mkdir(parents=True)
    vid = ucf / "Abuse" / "Abuse001_x264.mp4"
    vid.write_bytes(b"fake")

    items = discover_videos(ucf, feat)
    assert len(items) == 1
    assert items[0].folder == "Abuse"
    assert items[0].video_id == "Abuse001_x264"
    assert is_extracted(items[0]) is False

    # Write valid .npy + .json pair
    items[0].npy_path.parent.mkdir(parents=True)
    arr = l2_normalize(np.ones((4, FEATURE_DIM), dtype=np.float32))
    np.save(items[0].npy_path, arr)
    items[0].json_path.write_text(json.dumps({"n_windows": 4}), encoding="utf-8")

    assert is_extracted(items[0]) is True
    summary = scan_summary(items)
    assert summary == {"Abuse": {"total": 1, "done": 1, "todo": 0}}


def test_is_extracted_rejects_mismatched_shape(tmp_path):
    item = VideoItem(
        folder="Abuse",
        video_id="v1",
        video_path=tmp_path / "v1.mp4",
        npy_path=tmp_path / "v1.npy",
        json_path=tmp_path / "v1.json",
    )
    np.save(item.npy_path, np.ones((2, FEATURE_DIM), dtype=np.float32))
    item.json_path.write_text(json.dumps({"n_windows": 5}), encoding="utf-8")
    assert is_extracted(item) is False


def test_build_r3d18_embedder_optional_torch():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from threat_detection.features.extract import build_r3d18_embedder

    embed_fn, _ = build_r3d18_embedder(device="cpu", weights="none")
    dummy = np.zeros((2, 3, FRAMES_PER_CLIP, 112, 112), dtype=np.float32)
    out = embed_fn(dummy)
    assert out.shape == (2, FEATURE_DIM)
    assert out.dtype == np.float32
