import numpy as np
import pytest

from threat_detection.data.splits import VideoRecord, build_cv_splits, scene_group_key
from threat_detection.evaluation.cv_runner import (
    binary_roc_auc,
    classification_metrics,
    evaluate_final_holdout,
    run_cv_experiment,
)
from threat_detection.features.extract import FEATURE_DIM, l2_normalize
from threat_detection.models.classifier import CLASS_NAMES, CLASS_TO_IDX, ClassifierTrainConfig
from threat_detection.models.mil import MILTrainConfig


def test_binary_roc_auc_and_classification_metrics():
    assert binary_roc_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == 1.0
    assert binary_roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == 0.5

    m = classification_metrics([0, 1, 2], [0, 1, 0], class_names=("Normal", "Abuse", "Assault"))
    assert m["accuracy"] == pytest.approx(2 / 3, abs=1e-3)


def test_run_cv_experiment_and_holdout_gate(tmp_path):
    pytest.importorskip("torch")
    rng = np.random.default_rng(123)
    feat_dir = tmp_path / "features"
    records = []

    specs = [
        ("Training_Normal_Videos_Anomaly", "Normal", False, 6),
        ("Abuse", "Abuse", True, 4),
        ("Assault", "Assault", True, 4),
        ("Fighting", "Fighting", True, 4),
        ("RoadAccidents", "RoadAccidents", True, 4),
        ("Testing_Normal_Videos_Anomaly", "Normal", False, 2),
        ("Robbery", "Robbery", True, 2),
    ]
    for folder, label, is_threat, count in specs:
        (feat_dir / folder).mkdir(parents=True)
        cls_idx = CLASS_TO_IDX["Normal"] if label in ("Normal", "Robbery") else CLASS_TO_IDX[label]
        for i in range(count):
            vid = f"{folder}_{i:02d}"
            arr = rng.normal(0.0, 0.05, size=(4, FEATURE_DIM)).astype(np.float32)
            arr[:, cls_idx] += 3.0
            if label == "Robbery":
                arr[:, CLASS_TO_IDX["Abuse"]] += 3.0
            np.save(feat_dir / folder / f"{vid}.npy", l2_normalize(arr))
            records.append(
                VideoRecord(vid, folder, label, is_threat, scene_group_key(folder, vid))
            )

    splits = build_cv_splits(records, n_folds=2, seed=42)
    out_dir = tmp_path / "cv_out"
    summary = run_cv_experiment(
        splits=splits,
        feature_dir=feat_dir,
        mil_cfg=MILTrainConfig(epochs=8, batch_pairs=6, dropout=0.0, seed=42),
        clf_cfg=ClassifierTrainConfig(epochs=15, lr=5e-3, dropout=0.0, seed=42),
        out_dir=out_dir,
        device="cpu",
    )
    assert summary["n_folds"] == 2
    assert summary["mean_val_roc_auc"] > 0.8
    assert set(summary["pooled_classification"]["per_class"].keys()) == set(CLASS_NAMES)
    assert (out_dir / "cv_summary.json").exists()
    assert (out_dir / "mil_fold_0.pt").exists()

    # Holdout gate must refuse unless confirm_frozen=True
    from threat_detection.models.mil import build_mil_mlp

    dummy_mil = build_mil_mlp()
    with pytest.raises(PermissionError, match="Stop-and-ask gate"):
        evaluate_final_holdout(splits, feat_dir, dummy_mil, threshold=0.5, confirm_frozen=False, device="cpu")

    holdout = evaluate_final_holdout(
        splits, feat_dir, dummy_mil, threshold=0.5, confirm_frozen=True, device="cpu"
    )
    assert holdout["final_test_normal"]["n_videos"] == 2
    assert holdout["stress_test_oos"]["n_videos"] == 2
    assert len(CLASS_NAMES) == 5
