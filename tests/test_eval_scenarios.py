import json

import numpy as np
import pytest
from scripts.eval_scenarios import evaluate_out_of_fold_scenarios, render_scenario_eval_markdown

from threat_detection.features.extract import FEATURE_DIM, l2_normalize
from threat_detection.models.classifier import CLASS_NAMES, build_threat_mlp
from threat_detection.models.mil import build_mil_mlp


def test_evaluate_out_of_fold_scenarios_synthetic(tmp_path):
    torch = pytest.importorskip("torch")

    feat_dir = tmp_path / "features"
    cv_dir = tmp_path / "cv"
    cv_dir.mkdir(parents=True, exist_ok=True)

    # Create distinct train (*002) and val (*001) videos across 5 scenarios
    train_records = []
    val_records = []
    for cname in CLASS_NAMES:
        folder = "Training_Normal_Videos_Anomaly" if cname == "Normal" else cname
        vdir = feat_dir / folder
        vdir.mkdir(parents=True, exist_ok=True)
        for suffix, target in [("001_x264", val_records), ("002_x264", train_records)]:
            vid = f"{cname}{suffix}"
            arr = l2_normalize(np.ones((6, FEATURE_DIM), dtype=np.float32))
            np.save(vdir / f"{vid}.npy", arr)
            target.append(
                {
                    "video_id": vid,
                    "folder": folder,
                    "label": cname,
                    "is_threat": cname != "Normal",
                    "group_key": vid,
                }
            )

    splits = {
        "schema_version": 1,
        "seed": 42,
        "n_folds": 1,
        "folds": [{"fold": 0, "train": train_records, "val": val_records}],
        "final_test_normal": [],
        "stress_test_oos": [],
    }
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(json.dumps(splits), encoding="utf-8")

    mil = build_mil_mlp()
    clf = build_threat_mlp()
    torch.save(mil.state_dict(), cv_dir / "mil_fold_0.pt")
    torch.save(clf.state_dict(), cv_dir / "clf_fold_0.pt")
    (cv_dir / "fold_0_meta.json").write_text(json.dumps({"fold": 0, "val_threshold": 0.1}), encoding="utf-8")

    report = evaluate_out_of_fold_scenarios(
        splits_path=splits_path,
        feature_dir=feat_dir,
        cv_dir=cv_dir,
        holdout_path=None,
        device="cpu",
    )
    assert report["n_videos"] == 5
    assert set(report["scenarios"].keys()) == set(CLASS_NAMES)
    assert len(report["confusion_matrix"]) == 5

    md = render_scenario_eval_markdown(report)
    assert "Scenario-Wise Breakdown" in md
    assert "RoadAccidents" in md
    assert "Abuse" in md
