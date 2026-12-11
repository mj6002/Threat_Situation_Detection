import numpy as np
import pytest

from threat_detection.features.extract import FEATURE_DIM, l2_normalize
from threat_detection.models.classifier import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    ClassifierTrainConfig,
    predict_proba,
    select_training_windows,
    train_classifier_fold,
)
from threat_detection.models.mil import MILTrainConfig, train_mil_fold


def test_select_training_windows_rejects_out_of_scope_class():
    pytest.importorskip("torch")
    bag = l2_normalize(np.ones((3, FEATURE_DIM), dtype=np.float32))
    mil_cfg = MILTrainConfig(epochs=2, batch_pairs=2, seed=1)
    mil_model, _ = train_mil_fold([bag, -bag], [1, 0], config=mil_cfg, device="cpu")

    with pytest.raises(ValueError, match="Unsupported training label"):
        select_training_windows(mil_model, [bag], ["Robbery"], device="cpu")


def test_train_classifier_fold_separates_classes():
    pytest.importorskip("torch")
    rng = np.random.default_rng(11)

    bags = []
    labels = []
    for cls_idx, cls_name in enumerate(CLASS_NAMES):
        for _ in range(3):
            feat = rng.normal(0.0, 0.05, size=(4, FEATURE_DIM)).astype(np.float32)
            feat[:, cls_idx] += 3.0
            bags.append(l2_normalize(feat))
            labels.append(cls_name)

    mil_labels = [0 if lbl == "Normal" else 1 for lbl in labels]
    mil_model, _ = train_mil_fold(
        bags,
        mil_labels,
        config=MILTrainConfig(epochs=10, batch_pairs=6, dropout=0.0, seed=11),
        device="cpu",
    )
    x_tr, y_tr = select_training_windows(mil_model, bags, labels, top_k_threat=2, top_k_normal=2, device="cpu")
    clf, losses = train_classifier_fold(
        x_tr,
        y_tr,
        config=ClassifierTrainConfig(epochs=40, lr=5e-3, dropout=0.0, seed=11),
        device="cpu",
    )
    assert losses[-1] < losses[0]

    for cls_name in CLASS_NAMES:
        probe = np.zeros((1, FEATURE_DIM), dtype=np.float32)
        probe[0, CLASS_TO_IDX[cls_name]] = 1.0
        probs = predict_proba(clf, probe, device="cpu")
        assert probs.shape == (1, len(CLASS_NAMES))
        assert np.isclose(probs.sum(), 1.0, atol=1e-5)
        assert int(probs.argmax()) == CLASS_TO_IDX[cls_name]
