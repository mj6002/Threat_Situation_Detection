import numpy as np
import pytest

from threat_detection.features.extract import FEATURE_DIM, l2_normalize
from threat_detection.models.mil import (
    MILAnomalyDetector,
    MILTrainConfig,
    calibrate_normal_threshold,
    load_bag_features,
    score_bag,
    train_mil_fold,
)
from threat_detection.types import Segment


def test_calibrate_normal_threshold_quantile():
    scores = [np.array([0.1, 0.2, 0.3], dtype=np.float32), np.array([0.4, 0.8], dtype=np.float32)]
    thr = calibrate_normal_threshold(scores, quantile=0.8)
    assert np.isclose(thr, np.quantile([0.1, 0.2, 0.3, 0.4, 0.8], 0.8))


def test_load_bag_features_blocks_testing_normal_and_oos_for_training(tmp_path):
    with pytest.raises(ValueError, match="Leakage violation"):
        load_bag_features(
            [{"folder": "Testing_Normal_Videos_Anomaly", "video_id": "N001", "is_threat": False}],
            tmp_path,
            for_training=True,
        )
    with pytest.raises(ValueError, match="Leakage violation"):
        load_bag_features(
            [{"folder": "Robbery", "video_id": "R001", "is_threat": True}],
            tmp_path,
            for_training=True,
        )


def test_train_mil_fold_separates_synthetic_bags():
    pytest.importorskip("torch")
    rng = np.random.default_rng(7)

    # Normal bags cluster around -e0; threat bags have an anomalous window near +e0
    norm_bags = []
    pos_bags = []
    for _ in range(6):
        n_feat = rng.normal(0.0, 0.1, size=(5, FEATURE_DIM)).astype(np.float32)
        n_feat[:, 0] -= 2.0
        norm_bags.append(l2_normalize(n_feat))

        p_feat = rng.normal(0.0, 0.1, size=(5, FEATURE_DIM)).astype(np.float32)
        p_feat[:, 0] -= 2.0
        p_feat[2, 0] += 4.5  # anomalous event in window 2
        pos_bags.append(l2_normalize(p_feat))

    cfg = MILTrainConfig(epochs=30, batch_pairs=8, lr=5e-3, dropout=0.0, seed=7)
    model, losses = train_mil_fold(pos_bags + norm_bags, [1] * 6 + [0] * 6, config=cfg, device="cpu")
    assert losses[-1] < losses[0]

    pos_scores = score_bag(model, pos_bags[0], device="cpu")
    neg_scores = score_bag(model, norm_bags[0], device="cpu")
    assert pos_scores.max() > neg_scores.max()

    detector = MILAnomalyDetector(model)
    out = detector.predict(Segment(frames=[], timestamps=[0.0, 3.0], poses=pos_bags[0][2]))
    assert out.name == "anomaly_mil"
    assert 0.0 <= out.score <= 1.0
