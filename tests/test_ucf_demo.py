import json

import numpy as np
import pytest

from scripts.run_ucf_demo import run_ucf_inference
from threat_detection.features.extract import FEATURE_DIM, l2_normalize
from threat_detection.models.classifier import build_threat_mlp
from threat_detection.models.mil import build_mil_mlp
from threat_detection.models.ucf_detector import UCFThreatDetector, save_ucf_bundle


def test_run_ucf_inference_on_cached_npy(tmp_path):
    pytest.importorskip("torch")
    mil = build_mil_mlp()
    clf = build_threat_mlp()
    bundle = tmp_path / "bundle.pt"
    save_ucf_bundle(bundle, mil, clf, threshold=0.2)

    npy_path = tmp_path / "Abuse001_x264.npy"
    np.save(npy_path, l2_normalize(np.ones((4, FEATURE_DIM), dtype=np.float32)))

    out_dir = tmp_path / "demo"
    summary = run_ucf_inference(
        npy_path,
        bundle_path=bundle,
        threshold=0.0,
        min_consecutive=2,
        cooldown_seconds=5.0,
        out_dir=out_dir,
        device="cpu",
    )
    assert summary["n_windows"] == 4
    assert summary["n_alerts"] >= 1
    assert (out_dir / "Abuse001_x264_timeline.csv").exists()
    assert (out_dir / "Abuse001_x264_summary.json").exists()


def test_run_ucf_inference_on_synthetic_video(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    import cv2

    clip = tmp_path / "RoadAccidents001.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for _ in range(60):  # 6 seconds -> 2 windows of 3s
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    def fake_embed(clips: np.ndarray) -> np.ndarray:
        return np.ones((clips.shape[0], FEATURE_DIM), dtype=np.float32)

    det = UCFThreatDetector(build_mil_mlp(), build_threat_mlp(), threshold=0.2, embed_clips_fn=fake_embed, device="cpu")
    summary = run_ucf_inference(
        clip,
        detector=det,
        threshold=0.0,
        min_consecutive=2,
        cooldown_seconds=5.0,
        out_dir=tmp_path / "demo_vid",
    )
    assert summary["n_windows"] == 2
    saved = json.loads((tmp_path / "demo_vid" / "RoadAccidents001_summary.json").read_text(encoding="utf-8"))
    assert saved["n_alerts"] == 1
