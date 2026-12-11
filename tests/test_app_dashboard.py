"""Tests for app/runner discovery, check_all diagnostics, run_demo_video, and dashboard modules."""
from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path

import cv2
import numpy as np
import pytest
from app.runner import build_available_pipeline, load_config
from scripts.check_all import run_all_checks
from scripts.run_demo_video import run_demo_for_video


def test_runner_discovery_without_and_with_tracks_and_model(tmp_path: Path) -> None:
    """Verify build_available_pipeline enables Crowd always and discovers tracks/model."""
    cfg = load_config()
    empty_tracks = tmp_path / "empty_tracks"
    missing_model = tmp_path / "missing.joblib"

    pipeline_base, statuses_base = build_available_pipeline(
        cfg,
        tracks_dir=empty_tracks,
        violence_model_path=missing_model,
    )
    by_name = {s.name: s for s in statuses_base}
    assert by_name["crowd"].active is True
    assert by_name["harassment_risk"].active is False
    assert by_name["harassment_risk"].label == "Risk-pattern"
    assert by_name["violence"].active is False
    assert [d.name for d in pipeline_base.detectors] == ["crowd"]

    # Create cached track JSON and dummy violence model artefact
    tracks_dir = tmp_path / "tracks"
    tracks_dir.mkdir(parents=True, exist_ok=True)
    (tracks_dir / "sample.json").write_text('{"1": [[0.0, 10, 10, 50, 120]]}', encoding="utf-8")
    dummy_model = tmp_path / "violence_lr.joblib"
    dummy_model.write_bytes(b"placeholder")

    pipeline_full, statuses_full = build_available_pipeline(
        cfg,
        tracks_dir=tracks_dir,
        violence_model_path=dummy_model,
    )
    by_name_full = {s.name: s for s in statuses_full}
    assert by_name_full["crowd"].active is True
    assert by_name_full["harassment_risk"].active is True
    assert by_name_full["violence"].active is True
    assert [d.name for d in pipeline_full.detectors] == ["crowd", "harassment_risk", "violence"]


def test_dashboard_modules_import_and_execute_cleanly() -> None:
    """Smoke-import app modules and verify Streamlit page files execute cleanly."""
    for mod_name in ("app.alert_store", "app.runner", "app.ui_common", "app.dashboard"):
        mod = importlib.import_module(mod_name)
        assert mod is not None

    pages_dir = Path("app/pages")
    page_files = sorted(pages_dir.glob("*.py"))
    assert len(page_files) == 4
    for page_path in page_files:
        spec = importlib.util.spec_from_file_location(f"smoke_{page_path.stem}", page_path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)


def test_check_all_reports_no_failures() -> None:
    """Health check passes all critical checks in this repository."""
    rows = run_all_checks()
    assert rows
    fails = [r for r in rows if r["status"] == "FAIL"]
    assert fails == []


def test_run_demo_video_writes_h264_mp4_csv_and_plot(tmp_path: Path) -> None:
    """Smoke-run run_demo_video on a tiny synthetic AVI and confirm H.264 re-encode."""
    clip_path = tmp_path / "tiny_demo.avi"
    fps = 10.0
    writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 120))
    assert writer.isOpened()
    rng = np.random.default_rng(7)
    base = rng.integers(30, 220, size=(120, 160, 3), dtype=np.uint8)
    try:
        for i in range(45):
            shifted = np.roll(base, shift=i * 2, axis=1)
            writer.write(shifted)
    finally:
        writer.release()

    cfg = load_config()
    out_dir = tmp_path / "demo_out"
    db_path = tmp_path / "alerts.db"
    summary = run_demo_for_video(
        clip_path,
        config=cfg,
        hop=0.5,
        out_dir=out_dir,
        store_backend="sqlite",
        store_path=db_path,
    )
    assert summary["segments"] > 0
    assert Path(summary["csv_path"]).exists()
    assert Path(summary["plot_path"]).exists()
    assert summary["video_path"] is not None and Path(summary["video_path"]).exists()
    assert summary["h264_reencoded"] is True
    assert db_path.exists()


def test_log_alert_if_triggered_writes_top_detector(tmp_path: Path) -> None:
    """Verify log_alert_if_triggered uses FusedResult.top_detector and writes to AlertStore."""
    from app.alert_store import SQLiteAlertStore
    from app.runner import log_alert_if_triggered

    from threat_detection.fusion.threat_score import FusedResult
    from threat_detection.pipeline import PipelineResult
    from threat_detection.types import DetectorOutput, Segment

    store = SQLiteAlertStore(tmp_path / "alert_trigger.db")
    seg = Segment(frames=[], timestamps=[10.0, 12.5])
    out = DetectorOutput(name="crowd", score=0.81, confidence=0.92, meta={})
    fused = FusedResult(score=0.81, uncertain=False, top_detector="crowd", used=["crowd"])
    res = PipelineResult(timestamp=12.5, outputs=[out], fused=fused, alert=True)

    aid = log_alert_if_triggered(store, "umn_s2_q03.avi", seg, res)
    assert aid is not None
    rows = store.list_alerts()
    assert len(rows) == 1
    assert rows[0]["detector"] == "crowd"
    assert rows[0]["fused_score"] == pytest.approx(0.81)

