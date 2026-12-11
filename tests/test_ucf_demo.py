import json
import sys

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


def test_run_ucf_inference_logs_to_sqlite_store(tmp_path):
    if sys.version_info < (3, 11):
        return  # app.alert_store uses datetime.UTC (Python 3.11+)
    pytest.importorskip("torch")
    from app.alert_store import SQLiteAlertStore

    mil = build_mil_mlp()
    clf = build_threat_mlp()
    bundle = tmp_path / "bundle.pt"
    save_ucf_bundle(bundle, mil, clf, threshold=0.2)

    npy_path = tmp_path / "Fighting001_x264.npy"
    np.save(npy_path, l2_normalize(np.ones((3, FEATURE_DIM), dtype=np.float32)))

    db_path = tmp_path / "alerts.db"
    run_ucf_inference(
        npy_path,
        bundle_path=bundle,
        threshold=0.0,
        min_consecutive=2,
        cooldown_seconds=5.0,
        out_dir=tmp_path / "demo_db",
        device="cpu",
        db_path=db_path,
    )
    rows = SQLiteAlertStore(db_path).list_alerts()
    assert len(rows) >= 1
    assert rows[0]["detector"] == "violence"
    assert "predicted_class=" in rows[0]["reviewer_note"]


def test_report_ucf_eval_markdown():
    from scripts.report_ucf_eval import render_ucf_eval_markdown

    cv = {
        "n_folds": 1,
        "mean_val_roc_auc": 0.91,
        "mean_val_accuracy": 0.85,
        "mean_val_macro_f1": 0.83,
        "mean_val_false_alarms_per_hour": 1.5,
        "folds": [
            {
                "fold": 0,
                "n_train": 40,
                "n_val": 10,
                "val_roc_auc": 0.91,
                "val_threshold": 0.62,
                "val_false_alarms_per_hour": 1.5,
                "val_classification": {"accuracy": 0.85, "macro_f1": 0.83},
            }
        ],
    }
    holdout = {
        "final_test_normal": {"n_videos": 10, "total_hours": 1.2, "false_alerts": 1, "false_alarms_per_hour": 0.8333},
        "stress_test_oos": {"n_videos": 4, "detected_above_threshold": 3, "detection_rate": 0.75},
    }
    md = render_ucf_eval_markdown(cv, holdout=holdout)
    assert "0.9100" in md
    assert "Testing_Normal_Videos_Anomaly" in md
    assert "Out-of-scope stress videos" in md

