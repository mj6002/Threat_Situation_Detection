import numpy as np
import pytest

from threat_detection.alerts.temporal import PersistenceAlerter
from threat_detection.features.extract import FEATURE_DIM, l2_normalize
from threat_detection.models.classifier import CLASS_NAMES, CLASS_TO_IDX, build_threat_mlp
from threat_detection.detectors.violence import ViolenceDetector
from threat_detection.models.mil import build_mil_mlp
from threat_detection.models.ucf_detector import UCFThreatDetector, save_ucf_bundle
from threat_detection.pipeline import ThreatPipeline
from threat_detection.types import Segment


def test_ucf_threat_detector_bundle_and_pipeline(tmp_path):
    pytest.importorskip("torch")
    mil = build_mil_mlp()
    clf = build_threat_mlp()
    bundle = tmp_path / "ucf_bundle.pt"
    save_ucf_bundle(bundle, mil, clf, threshold=0.45)

    det = UCFThreatDetector.from_bundle(bundle, device="cpu")
    vec = l2_normalize(np.ones((1, FEATURE_DIM), dtype=np.float32))[0]
    out = det.predict(Segment(frames=[], timestamps=[0.0, 3.0], poses=vec))

    assert out.name == "violence"
    assert 0.0 <= out.score <= 1.0
    assert 0.0 <= out.confidence <= 1.0
    assert out.meta["predicted_class"] in CLASS_NAMES
    assert set(out.meta["class_probs"].keys()) == set(CLASS_NAMES)
    assert isinstance(out.meta["above_mil_threshold"], bool)

    # Confirm ThreatPipeline + PersistenceAlerter integration
    pipeline = ThreatPipeline([det], PersistenceAlerter(threshold=0.0, min_consecutive=2, cooldown_seconds=10.0))
    assert pipeline.process_segment(Segment(frames=[], timestamps=[0.0, 3.0], poses=vec)).alert is False
    assert pipeline.process_segment(Segment(frames=[], timestamps=[3.0, 6.0], poses=vec)).alert is True


def test_ucf_threat_detector_from_bgr_frames_with_mock_embedder():
    pytest.importorskip("torch")
    pytest.importorskip("cv2")
    mil = build_mil_mlp()
    clf = build_threat_mlp()

    def fake_embed(clips: np.ndarray) -> np.ndarray:
        assert clips.shape[1:] == (3, 16, 112, 112)
        out = np.zeros((clips.shape[0], FEATURE_DIM), dtype=np.float32)
        out[:, CLASS_TO_IDX["Fighting"]] = 1.0
        return out

    det = UCFThreatDetector(mil, clf, threshold=0.5, embed_clips_fn=fake_embed, device="cpu")
    frames = [np.zeros((240, 320, 3), dtype=np.uint8) for _ in range(12)]
    out = det.predict(Segment(frames=frames, timestamps=[0.0, 3.0]))
    assert out.name == "violence"
    assert 0.0 <= out.score <= 1.0


def test_violence_detector_lazy_loads_ucf_bundle(tmp_path):
    pytest.importorskip("torch")
    bundle = tmp_path / "ucf_bundle.pt"
    save_ucf_bundle(bundle, build_mil_mlp(), build_threat_mlp(), threshold=0.5)

    vdet = ViolenceDetector(bundle_path=bundle, device="cpu")
    vec = l2_normalize(np.ones((1, FEATURE_DIM), dtype=np.float32))[0]
    out = vdet.predict(Segment(frames=[], timestamps=[0.0, 3.0], poses=vec))
    assert out.name == "violence"
    assert 0.0 <= out.score <= 1.0

