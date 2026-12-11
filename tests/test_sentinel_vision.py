"""Integration tests for Sentinel Vision UI pages, services, video handling, and SQLite flow."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import cv2
import numpy as np
from app.runner import load_config
from services.alert_service import AlertService, classify_risk_level
from services.pipeline_service import (
    create_runtime_pipeline,
    describe_detector_output,
    get_pipeline_readiness,
    iter_source_segments,
    run_synthetic_risk_check,
)
from services.video_service import (
    draw_sentinel_frame_overlay,
    inspect_video,
    list_local_sample_videos,
    save_uploaded_video,
)
from ui.pages.about import render_about_page
from ui.pages.alert_centre import render_alert_centre_page
from ui.pages.analytics import render_analytics_page
from ui.pages.detection_modules import render_detection_modules_page
from ui.pages.how_it_works import render_how_it_works_page
from ui.pages.live_monitoring import render_live_monitoring_page
from ui.pages.overview import render_overview_page


def _write_test_video(path: Path, n_frames: int = 24, fps: float = 10.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (160, 120))
    assert writer.isOpened()
    rng = np.random.default_rng(11)
    base = rng.integers(30, 220, size=(120, 160, 3), dtype=np.uint8)
    try:
        for i in range(n_frames):
            writer.write(np.roll(base, shift=i * 2, axis=1))
    finally:
        writer.release()


def test_app_entrypoint_imports_cleanly() -> None:
    """Primary app.py script loads and executes main() without errors."""
    spec = importlib.util.spec_from_file_location("sentinel_app_entry", Path("app.py"))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert hasattr(mod, "main")
    mod.main()


def test_pipeline_readiness_honest_statuses() -> None:
    """All three detector modules reflect actual repo implementation status."""
    repo_root = Path.cwd()
    cfg = load_config()
    rows = get_pipeline_readiness(cfg, repo_root)
    by_stage = {r["stage"]: r["status"] for r in rows}

    assert by_stage["Crowd / Stampede"] == "Ready"
    assert by_stage["Frame Sampling"] == "Ready"
    assert by_stage["Fusion & Alerts"] == "Ready"
    # Role A modules remain unimplemented stubs in this repo unless completed
    assert by_stage["Violence / Abuse"] in {"In Development", "Ready"}
    assert by_stage["Risk-pattern"] in {"Awaiting Tracks", "Ready (Rule Engine)"}


def test_video_upload_validation_and_invalid_handling(tmp_path: Path) -> None:
    """Valid AVI/MP4 bytes decode cleanly; corrupt files fail gracefully without exceptions."""
    valid_path = tmp_path / "source.avi"
    _write_test_video(valid_path, n_frames=20, fps=10.0)
    saved = save_uploaded_video(valid_path.read_bytes(), "demo_clip.avi", temp_dir=tmp_path / "uploads")
    assert saved.exists()

    meta_ok = inspect_video(saved)
    assert meta_ok.readable is True
    assert meta_ok.width == 160
    assert meta_ok.height == 120
    assert meta_ok.frame_count == 20

    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"corrupt stream bytes")
    meta_bad = inspect_video(corrupt)
    assert meta_bad.readable is False
    assert meta_bad.error != ""

    meta_missing = inspect_video(tmp_path / "missing.mp4")
    assert meta_missing.readable is False
    assert "does not exist" in meta_missing.error


def test_pipeline_execution_overlay_and_alert_persistence(tmp_path: Path) -> None:
    """Run actual ThreatPipeline on synthetic video and persist alerts, evidence, and runs."""
    repo_root = Path.cwd()
    clip = tmp_path / "run.avi"
    _write_test_video(clip, n_frames=40, fps=10.0)

    cfg, pipeline, statuses = create_runtime_pipeline(repo_root, use_calibrated_v2=False)
    assert any(s.name == "crowd" and s.active for s in statuses)

    svc = AlertService(
        db_path=tmp_path / "sentinel.db",
        evidence_dir=tmp_path / "frames",
        critical_threshold=float(cfg["alerts"]["threshold"]),
    )

    segs = list(iter_source_segments(clip, cfg, hop_seconds=0.5))
    assert len(segs) > 0

    history: list[float] = []
    last_frame = None
    for seg in segs:
        res = pipeline.process_segment(seg)
        history.append(res.fused.score)
        last_frame = seg.frames[-1]
        hud = draw_sentinel_frame_overlay(
            last_frame,
            timestamp=res.timestamp,
            fused_score=res.fused.score,
            confidence=res.outputs[0].confidence,
            detector_scores={o.name: o.score for o in res.outputs},
            alert=res.alert,
            alert_threshold=float(cfg["alerts"]["threshold"]),
            history=history,
            show_motion_overlay=True,
            prev_frame_bgr=last_frame,
        )
        assert hud.shape == last_frame.shape

    aid = svc.record_alert(
        source=clip.name,
        segment_start=1.0,
        segment_end=3.5,
        detector="crowd",
        score=0.75,
        confidence=0.90,
        fused_score=0.75,
        explanation=describe_detector_output(pipeline.process_segment(segs[0]).outputs[0]),
        detector_scores={"crowd": 0.75},
        evidence_frame_bgr=last_frame,
    )
    assert aid >= 1

    svc.record_analysis_run(
        source=clip.name,
        total_segments=len(segs),
        duration_s=4.0,
        processing_s=0.45,
        alerts_raised=1,
        max_fused_score=0.75,
        detectors_active=["Crowd"],
    )

    assert classify_risk_level(0.75, 0.6) == "Critical"
    assert classify_risk_level(0.45, 0.6) == "Elevated"
    assert classify_risk_level(0.10, 0.6) == "Normal"

    enriched = svc.list_enriched_alerts({"risk_level": "Critical"})
    assert len(enriched) == 1
    assert Path(enriched[0]["evidence_path"]).exists()
    assert svc.update_review(aid, "confirmed", "Verified panicking cluster") is True
    assert svc.update_review(aid, "new", "") is True

    kpis = svc.get_overview_kpis()
    assert kpis["videos_analysed"] == 1
    assert kpis["potential_alerts"] == 1
    assert kpis["crowd_risk_indicators"] == 1


def test_all_seven_pages_render_empty_and_populated(tmp_path: Path) -> None:
    """Execute all 7 page render functions cleanly on empty and populated SQLite states."""
    repo_root = Path.cwd()
    cfg = load_config()
    readiness = get_pipeline_readiness(cfg, repo_root)

    empty_svc = AlertService(db_path=tmp_path / "empty.db", evidence_dir=tmp_path / "empty_frames")
    render_overview_page(repo_root=repo_root, config=cfg, alert_service=empty_svc, readiness_rows=readiness)
    render_live_monitoring_page(repo_root=repo_root, config=cfg, alert_service=empty_svc)
    render_detection_modules_page(repo_root=repo_root, config=cfg)
    render_alert_centre_page(repo_root=repo_root, config=cfg, alert_service=empty_svc)
    render_analytics_page(repo_root=repo_root, alert_service=empty_svc)
    render_how_it_works_page(readiness_rows=readiness)
    render_about_page(repo_root=repo_root)

    # Populated path
    empty_svc.record_alert(
        source="umn_s2_q03.avi",
        segment_start=10.5,
        segment_end=13.0,
        detector="harassment_risk",
        score=0.86,
        confidence=0.95,
        fused_score=0.86,
        explanation="Synthetic test alert",
        detector_scores={"harassment_risk": 0.86},
    )
    render_overview_page(repo_root=repo_root, config=cfg, alert_service=empty_svc, readiness_rows=readiness)
    render_alert_centre_page(repo_root=repo_root, config=cfg, alert_service=empty_svc)
    render_analytics_page(repo_root=repo_root, alert_service=empty_svc)

    out_risk = run_synthetic_risk_check("rapid_approach", cfg)
    assert out_risk.score >= 0.6
    samples = list_local_sample_videos(repo_root)
    assert isinstance(samples, list)


def test_live_monitoring_plotly_multiple_calls_no_duplicate_id() -> None:
    """Calling _render_timeline_plotly multiple times inside AppTest raises no duplicate ID error."""
    from streamlit.testing.v1 import AppTest

    repo_root = Path(__file__).resolve().parents[1].as_posix()
    script = f"""
import sys
sys.path.insert(0, {repo_root!r})
from ui.pages.live_monitoring import _render_timeline_plotly
rows = [
    {{"end": 2.5, "crowd_score": 0.1, "fused_score": 0.1, "alert": False}},
    {{"end": 3.0, "crowd_score": 0.2, "fused_score": 0.2, "alert": False}},
]
_render_timeline_plotly(rows, 0.6, chart_key="lm_timeline_live_2")
_render_timeline_plotly(rows, 0.6, chart_key="lm_timeline_done_2")
"""
    at = AppTest.from_string(script, default_timeout=20)
    at.run()
    assert not at.exception


def test_streamlit_apptest_live_monitoring_navigation() -> None:
    """Smoke-run Sentinel Vision with Streamlit AppTest across all navigation pages."""
    from streamlit.testing.v1 import AppTest

    app_file = Path(__file__).resolve().parents[1] / "app.py"
    at = AppTest.from_file(app_file, default_timeout=20)
    at.run()
    assert not at.exception
    for page_key in (
        "Live Monitoring",
        "Detection Modules",
        "Alert Centre",
        "Analytics",
        "How It Works",
        "About Project",
        "Overview",
    ):
        at.button(key=f"nav_{page_key}").click().run()
        assert not at.exception



