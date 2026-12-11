"""Page 2: Live Monitoring connected directly to ThreatPipeline with real pause/stop/resume."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import cv2
import pandas as pd
import streamlit as st
from app.alert_store import detector_display_label
from services.alert_service import AlertService, classify_risk_level
from services.pipeline_service import (
    create_runtime_pipeline,
    describe_detector_output,
    estimate_segment_count,
    get_pipeline_readiness,
    iter_source_segments,
    load_tracks_for_source,
    reset_pipeline,
)
from services.video_service import (
    SUPPORTED_UPLOAD_TYPES,
    VideoMetadata,
    draw_sentinel_frame_overlay,
    inspect_video,
    list_local_sample_videos,
    save_uploaded_video,
)

from ui.components import (
    render_disclaimer,
    render_empty_state,
    render_page_header,
    status_badge_html,
)

PROCESSING_STAGES: tuple[str, ...] = (
    "1. Video loading",
    "2. Frame sampling",
    "3. Person detection",
    "4. Object tracking",
    "5. Pose and motion extraction",
    "6. Threat detection",
    "7. Score fusion",
    "8. Temporal persistence",
    "9. Alert generation",
)


def _init_monitor_state() -> None:
    defaults: dict[str, Any] = {
        "lm_status": "idle",  # idle | running | paused | completed | stopped
        "lm_source_key": "",
        "lm_next_idx": 0,
        "lm_rows": [],
        "lm_pipeline": None,
        "lm_statuses": [],
        "lm_runtime_cfg": None,
        "lm_latest_frame_rgb": None,
        "lm_latest_scores": {},
        "lm_latest_confs": {},
        "lm_latest_fused": 0.0,
        "lm_latest_alert": False,
        "lm_latest_event_text": "No events analysed yet.",
        "lm_alerts_count": 0,
        "lm_elapsed_s": 0.0,
        "lm_error": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _reset_monitor_results(*, keep_source: bool = True) -> None:
    src = st.session_state.get("lm_source_key", "")
    st.session_state["lm_status"] = "idle"
    st.session_state["lm_next_idx"] = 0
    st.session_state["lm_rows"] = []
    st.session_state["lm_pipeline"] = None
    st.session_state["lm_latest_frame_rgb"] = None
    st.session_state["lm_latest_scores"] = {}
    st.session_state["lm_latest_confs"] = {}
    st.session_state["lm_latest_fused"] = 0.0
    st.session_state["lm_latest_alert"] = False
    st.session_state["lm_latest_event_text"] = "Results cleared. Ready for analysis."
    st.session_state["lm_alerts_count"] = 0
    st.session_state["lm_elapsed_s"] = 0.0
    st.session_state["lm_error"] = ""
    if not keep_source:
        st.session_state["lm_source_key"] = ""
    else:
        st.session_state["lm_source_key"] = src


def _render_stage_checklist(
    readiness: list[dict[str, Any]],
    current_state: str,
    processed_count: int,
    alerts_count: int,
) -> str:
    by_stage = {r["stage"]: r for r in readiness}
    lines: list[str] = []
    for stage_label in PROCESSING_STAGES:
        short = stage_label.split(". ", 1)[1]
        if short == "Video loading":
            badge = status_badge_html("Done" if processed_count > 0 or current_state == "running" else "Ready", "green")
        elif short == "Frame sampling":
            badge = status_badge_html(
                "Active" if current_state == "running" else ("Done" if processed_count > 0 else "Ready"),
                "blue" if current_state == "running" else "green",
            )
        elif short == "Person detection":
            st_val = by_stage["Person Detection"]["status"]
            badge = status_badge_html("Owner A Pending" if st_val == "In Development" else "Active", "amber" if st_val == "In Development" else "green")
        elif short == "Object tracking":
            st_val = by_stage["Object Tracking"]["status"]
            badge = status_badge_html("Cached Tracks" if st_val == "Cached Only" else ("Owner A Pending" if st_val == "In Development" else "Active"), "amber" if "In Dev" in st_val else "blue")
        elif short == "Pose and motion extraction":
            st_val = by_stage["Pose & Motion"]["status"]
            badge = status_badge_html("Owner A Pending" if st_val == "In Development" else "Active", "amber" if st_val == "In Development" else "green")
        elif short == "Threat detection":
            badge = status_badge_html("Crowd Active", "green")
        elif short == "Score fusion" or short == "Temporal persistence":
            badge = status_badge_html("Active", "green")
        else:
            badge = status_badge_html(f"{alerts_count} logged" if processed_count > 0 else "Ready", "red" if alerts_count > 0 else "muted")

        lines.append(
            f'<div style="display:flex;justify-content:space-between;align-items:center;'
            f'padding:0.28rem 0;border-bottom:1px solid #1E293B;font-size:0.8rem;">'
            f'<span style="color:#CBD5E1;">{stage_label}</span>{badge}</div>'
        )
    return "".join(lines)


def _render_timeline_plotly(
    rows: list[dict[str, Any]],
    threshold: float,
    chart_key: str = "lm_timeline_default",
) -> None:
    if not rows:
        render_empty_state(
            "Processing timeline empty",
            "Click Start Analysis to sample video frames and plot real ThreatPipeline scores over time.",
            icon="activity",
        )
        return

    try:
        import plotly.graph_objects as go
    except ImportError:
        df = pd.DataFrame(rows).set_index("end")[["fused_score", "crowd_score"]]
        st.line_chart(df, height=240)
        return

    fig = go.Figure()
    x_vals = [float(r["end"]) for r in rows]
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=[float(r["fused_score"]) for r in rows],
            mode="lines",
            name="Fused Risk Score",
            line={"color": "#3B82F6", "width": 2.4},
        )
    )
    fig.add_trace(
        go.Scatter(
            x=x_vals,
            y=[float(r.get("crowd_score", 0.0)) for r in rows],
            mode="lines",
            name="Crowd Score",
            line={"color": "#22D3EE", "width": 1.6, "dash": "dot"},
        )
    )
    alert_pts = [r for r in rows if r["alert"]]
    if alert_pts:
        fig.add_trace(
            go.Scatter(
                x=[float(r["end"]) for r in alert_pts],
                y=[float(r["fused_score"]) for r in alert_pts],
                mode="markers",
                name="Triggered Alert",
                marker={"color": "#EF4444", "size": 9, "symbol": "diamond"},
            )
        )
    fig.add_hline(y=threshold, line_dash="dash", line_color="#F59E0B", annotation_text=f"Alert Threshold ({threshold})")
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0B1120",
        font={"color": "#94A3B8", "family": "Inter, sans-serif", "size": 12},
        height=250,
        margin={"l": 12, "r": 12, "t": 18, "b": 12},
        yaxis={"range": [-0.02, 1.05], "gridcolor": "#1E293B", "title": "Score"},
        xaxis={"gridcolor": "#1E293B", "title": "Video Timestamp (s)"},
        legend={"orientation": "h", "y": 1.12, "x": 0},
    )
    st.plotly_chart(fig, use_container_width=True, key=chart_key)


def _render_right_status_panel(
    *,
    statuses: list[Any],
    scores: dict[str, float],
    confs: dict[str, float],
    fused_score: float,
    latest_alert: bool,
    latest_event_text: str,
    critical_th: float,
) -> None:
    st.markdown("#### Detection Status Panel")
    risk_lvl = classify_risk_level(fused_score, critical_threshold=critical_th)
    lvl_variant = "red" if latest_alert or risk_lvl == "Critical" else ("amber" if risk_lvl == "Elevated" else "green")
    st.markdown(
        f"""
        <div class="sv-card-elevated">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.45rem;">
                <span style="font-size:0.8rem;color:#94A3B8;text-transform:uppercase;">Current Fused Threat</span>
                {status_badge_html("ALERT ACTIVE" if latest_alert else risk_lvl, lvl_variant)}
            </div>
            <div style="font-size:1.85rem;font-weight:700;color:#F1F5F9;">{fused_score:.3f}</div>
            <div style="font-size:0.78rem;color:#94A3B8;margin-top:0.35rem;">{latest_event_text}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    by_key = {s.name: s for s in statuses}
    detector_cards = [
        ("violence", "Violence / Abuse Detector"),
        ("harassment_risk", "Harassment-Risk Detector (Risk-pattern)"),
        ("crowd", "Crowd-Risk Detector"),
    ]
    for key, title in detector_cards:
        st_obj = by_key.get(key)
        is_active = bool(st_obj and st_obj.active)
        reason = st_obj.reason if st_obj else "Module unavailable"
        score_str = f"{scores[key]:.3f}" if key in scores else "—"
        conf_str = f"{confs[key]:.3f}" if key in confs else "—"
        badge = status_badge_html("Active" if is_active else "Unavailable", "green" if is_active else "amber")
        st.markdown(
            f"""
            <div class="sv-card" style="padding:0.85rem 1rem;margin-bottom:0.65rem;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;">
                    <span style="font-weight:600;font-size:0.88rem;color:#F1F5F9;">{title}</span>
                    {badge}
                </div>
                <div style="display:flex;justify-content:space-between;font-size:0.82rem;color:#CBD5E1;margin-bottom:0.25rem;">
                    <span>Score: <strong>{score_str}</strong></span>
                    <span>Confidence: <strong>{conf_str}</strong></span>
                </div>
                <div style="font-size:0.74rem;color:#64748B;">{reason}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_live_monitoring_page(
    *,
    repo_root: Path,
    config: dict[str, Any],
    alert_service: AlertService,
) -> None:
    """Render Live Monitoring page connected to the real ThreatPipeline."""
    _init_monitor_state()

    lm_status = str(st.session_state["lm_status"])
    header_badge = {
        "running": ("Processing Active", "amber"),
        "paused": ("Analysis Paused", "blue"),
        "completed": ("Analysis Complete", "green"),
        "stopped": ("Analysis Stopped", "muted"),
    }.get(lm_status, ("Ready for Input", "green"))

    render_page_header(
        "Live Monitoring",
        "Stream local or uploaded footage through ThreatPipeline (Sampling -> Detectors -> Fusion -> Persistence -> SQLite).",
        status_label=header_badge[0],
        status_variant=header_badge[1],
        breadcrumb="Sentinel Vision / Live Monitoring",
    )
    render_disclaimer(
        "AI-assisted alerting for human review. Real-time live webcam streaming is omitted unless local camera integration is enabled; pre-recorded clips run through the exact pipeline."
    )

    # Input selector row
    in_col1, in_col2 = st.columns([1.2, 1.8])
    with in_col1:
        input_mode = st.radio(
            "Video Input Source",
            options=["Sample Demonstration Videos", "Upload Video"],
            horizontal=True,
            key="lm_input_mode",
        )
        v2_model_exists = (repo_root / "outputs" / "results" / "crowd_v2_model.yaml").exists()
        use_v2 = st.checkbox(
            "Use calibrated Crowd v2 weights (in memory)",
            value=v2_model_exists,
            disabled=not v2_model_exists,
            help="Loads outputs/results/crowd_v2_model.yaml without editing configs/default.yaml.",
        )
        default_hop = float(config.get("crowd", {}).get("eval_hop_s", 0.5))
        hop_s = st.slider("Segment hop (seconds)", min_value=0.25, max_value=2.0, value=default_hop, step=0.25)
        show_motion = st.checkbox("Overlay optical motion intensity map", value=False)

    selected_path: Path | None = None
    selected_source_label = ""
    meta: VideoMetadata | None = None

    with in_col2:
        if input_mode == "Upload Video":
            uploaded = st.file_uploader(
                "Upload a video clip (MP4, AVI, MOV, MKV, WEBM)",
                type=list(SUPPORTED_UPLOAD_TYPES),
                key="lm_uploader",
            )
            if uploaded is not None:
                try:
                    raw_bytes = uploaded.getvalue()
                    if not raw_bytes:
                        st.error("Uploaded file is empty (0 bytes). Please choose a valid video file.")
                    else:
                        selected_path = save_uploaded_video(raw_bytes, uploaded.name)
                        selected_source_label = f"upload:{uploaded.name}"
                        meta = inspect_video(selected_path)
                except OSError as exc:
                    st.error(f"Could not process uploaded file: {exc}")
        else:
            samples = list_local_sample_videos(repo_root)
            if samples:
                labels = [s["label"] for s in samples]
                chosen_lbl = st.selectbox("Select local sample video", options=labels, key="lm_sample_select")
                chosen_entry = next(s for s in samples if s["label"] == chosen_lbl)
                selected_path = Path(chosen_entry["path"])
                selected_source_label = str(chosen_entry["source_rel"])
                meta = inspect_video(selected_path)
            else:
                render_empty_state(
                    "No local sample videos found",
                    "Place clips under data/raw/umn/clips/ (.avi) or run scripts/fetch_drive_data.py to populate data/raw/ucf_crime/.",
                    icon="video",
                )

        if meta is not None:
            if meta.readable:
                st.markdown(
                    f"""
                    <div class="sv-card" style="padding:0.7rem 0.95rem;">
                        <div style="font-size:0.84rem;font-weight:600;color:#F1F5F9;">{meta.name}</div>
                        <div style="font-size:0.78rem;color:#94A3B8;margin-top:0.2rem;">
                            Resolution: {meta.width}x{meta.height} · FPS: {meta.fps} · Duration: {meta.duration_s:.2f}s · Frames: {meta.frame_count} · Size: {meta.size_mb:.2f} MiB
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.error(f"Invalid or unreadable video '{meta.name}': {meta.error}")
                selected_path = None

    # Reset stale results automatically if user picks a different clip
    new_src_key = f"{selected_source_label}|v2={use_v2}|hop={hop_s}"
    if selected_path is not None and st.session_state["lm_source_key"] not in ("", new_src_key):
        _reset_monitor_results(keep_source=False)
        st.session_state["lm_source_key"] = new_src_key
    elif selected_path is not None and st.session_state["lm_source_key"] == "":
        st.session_state["lm_source_key"] = new_src_key

    # Controls bar
    c_start, c_pause, c_stop, c_reset, c_clear = st.columns(5)
    valid_source = selected_path is not None and meta is not None and meta.readable
    is_running = st.session_state["lm_status"] == "running"
    is_paused = st.session_state["lm_status"] == "paused"

    start_label = "Resume Analysis" if is_paused else "Start Analysis"
    if c_start.button(start_label, type="primary", disabled=(not valid_source or is_running), use_container_width=True):
        if st.session_state["lm_status"] in ("idle", "completed", "stopped"):
            _reset_monitor_results(keep_source=True)
        st.session_state["lm_status"] = "running"
        st.rerun()

    if c_pause.button("Pause Analysis", disabled=not is_running, use_container_width=True):
        st.session_state["lm_status"] = "paused"
        st.rerun()

    if c_stop.button("Stop Analysis", disabled=not (is_running or is_paused), use_container_width=True):
        st.session_state["lm_status"] = "stopped"
        st.rerun()

    if c_reset.button("Reset", use_container_width=True):
        _reset_monitor_results(keep_source=True)
        st.rerun()

    if c_clear.button("Clear Results", use_container_width=True):
        _reset_monitor_results(keep_source=True)
        st.rerun()

    # Load runtime info for status panel even before running
    runtime_cfg, temp_pipeline, default_statuses = create_runtime_pipeline(repo_root, use_calibrated_v2=use_v2)
    statuses_display = st.session_state["lm_statuses"] or default_statuses
    readiness = get_pipeline_readiness(runtime_cfg, repo_root)
    alert_th = float(runtime_cfg["alerts"]["threshold"])

    # Main 2-column layout
    main_area, right_panel = st.columns([1.85, 1.0])

    with main_area:
        progress_ph = st.empty()
        banner_ph = st.empty()
        frame_ph = st.empty()
        timeline_ph = st.empty()
        with st.expander("Pipeline Processing Stages (9-Step Execution Trace)", expanded=is_running):
            stages_ph = st.empty()

        if selected_path is not None and meta is not None and meta.readable and st.session_state["lm_latest_frame_rgb"] is None:
            with st.expander("Source Video Preview", expanded=False):
                st.video(str(selected_path))

    with right_panel:
        status_panel_ph = st.empty()

    def _draw_static_ui() -> None:
        rows = st.session_state["lm_rows"]
        total_est = estimate_segment_count(meta, runtime_cfg, hop_s) if meta else max(1, len(rows))
        pct = min(1.0, len(rows) / float(max(1, total_est)))
        progress_ph.progress(pct, text=f"Processed {len(rows)} / ~{total_est} segments ({pct * 100:.0f}%)")

        if st.session_state["lm_latest_alert"]:
            banner_ph.error(st.session_state["lm_latest_event_text"])
        elif st.session_state["lm_error"]:
            banner_ph.error(st.session_state["lm_error"])
        elif rows:
            banner_ph.info(st.session_state["lm_latest_event_text"])

        if st.session_state["lm_latest_frame_rgb"] is not None:
            frame_ph.image(st.session_state["lm_latest_frame_rgb"], caption=f"Latest analysed frame ({selected_source_label})", width="stretch")
        elif valid_source and st.session_state["lm_status"] == "idle":
            render_empty_state(
                "Ready to inspect video",
                "Click Start Analysis above to sample frames and execute the real Sentinel Vision pipeline.",
                icon="video",
            )

        with timeline_ph.container():
            st.markdown("#### Risk Score Timeline")
            _render_timeline_plotly(rows, alert_th, chart_key=f"lm_timeline_static_{len(rows)}")

        stages_ph.markdown(
            _render_stage_checklist(
                readiness,
                st.session_state["lm_status"],
                len(rows),
                st.session_state["lm_alerts_count"],
            ),
            unsafe_allow_html=True,
        )

        with status_panel_ph.container():
            _render_right_status_panel(
                statuses=statuses_display,
                scores=st.session_state["lm_latest_scores"],
                confs=st.session_state["lm_latest_confs"],
                fused_score=float(st.session_state["lm_latest_fused"]),
                latest_alert=bool(st.session_state["lm_latest_alert"]),
                latest_event_text=str(st.session_state["lm_latest_event_text"]),
                critical_th=alert_th,
            )

    if not is_running or not valid_source:
        _draw_static_ui()
        return

    # Execute actual ThreatPipeline segment-by-segment
    assert selected_path is not None and meta is not None
    if st.session_state["lm_pipeline"] is None:
        reset_pipeline(temp_pipeline)
        st.session_state["lm_pipeline"] = temp_pipeline
        st.session_state["lm_statuses"] = default_statuses
        st.session_state["lm_runtime_cfg"] = runtime_cfg
    pipeline = st.session_state["lm_pipeline"]
    statuses_display = st.session_state["lm_statuses"]
    runtime_cfg = st.session_state["lm_runtime_cfg"]

    tracks_dir = repo_root / Path(runtime_cfg.get("app", {}).get("tracks_dir", "data/processed/tracks"))
    cached_tracks = load_tracks_for_source(selected_path, tracks_dir)
    total_est = estimate_segment_count(meta, runtime_cfg, hop_s)
    start_idx = int(st.session_state["lm_next_idx"])
    prev_frame_bgr = None
    t_run_start = time.perf_counter()

    try:
        for seg_idx, segment in enumerate(
            iter_source_segments(selected_path, runtime_cfg, hop_seconds=hop_s, cached_tracks=cached_tracks)
        ):
            if seg_idx < start_idx:
                if segment.frames:
                    prev_frame_bgr = segment.frames[-1]
                continue

            result = pipeline.process_segment(segment)
            det_scores = {o.name: float(o.score) for o in result.outputs}
            det_confs = {o.name: float(o.confidence) for o in result.outputs}
            fused_val = float(result.fused.score)
            conf_max = max(det_confs.values(), default=0.0)
            crowd_val = det_scores.get("crowd", 0.0)

            rows = st.session_state["lm_rows"]
            rows.append(
                {
                    "seg_idx": seg_idx,
                    "start": round(segment.start, 2),
                    "end": round(segment.end, 2),
                    "crowd_score": round(crowd_val, 4),
                    "fused_score": round(fused_val, 4),
                    "confidence": round(conf_max, 4),
                    "alert": bool(result.alert),
                }
            )
            st.session_state["lm_next_idx"] = seg_idx + 1
            st.session_state["lm_latest_scores"] = det_scores
            st.session_state["lm_latest_confs"] = det_confs
            st.session_state["lm_latest_fused"] = fused_val
            st.session_state["lm_latest_alert"] = bool(result.alert)

            top_out = next((o for o in result.outputs if o.name == result.fused.top_detector), None)
            if top_out is None and result.outputs:
                top_out = max(result.outputs, key=lambda o: o.score * o.confidence)
            explanation = describe_detector_output(top_out) if top_out else "No active detector outputs"
            st.session_state["lm_latest_event_text"] = (
                f"t={segment.end:.2f}s · {explanation}"
            )

            frame_bgr = segment.frames[-1] if segment.frames else None
            annotated_bgr = None
            if frame_bgr is not None:
                annotated_bgr = draw_sentinel_frame_overlay(
                    frame_bgr,
                    timestamp=result.timestamp,
                    fused_score=fused_val,
                    confidence=conf_max,
                    detector_scores=det_scores,
                    alert=bool(result.alert),
                    alert_threshold=alert_th,
                    history=[r["fused_score"] for r in rows],
                    tracks=segment.tracks,
                    poses=segment.poses,
                    prev_frame_bgr=prev_frame_bgr,
                    show_motion_overlay=show_motion,
                )
                prev_frame_bgr = frame_bgr
                st.session_state["lm_latest_frame_rgb"] = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

            if result.alert and top_out is not None:
                st.session_state["lm_alerts_count"] += 1
                alert_service.record_alert(
                    source=selected_source_label,
                    segment_start=segment.start,
                    segment_end=segment.end,
                    detector=top_out.name,
                    score=top_out.score,
                    confidence=top_out.confidence,
                    fused_score=fused_val,
                    explanation=explanation,
                    detector_scores=det_scores,
                    evidence_frame_bgr=annotated_bgr,
                )

            pct = min(1.0, len(rows) / float(max(1, total_est)))
            progress_ph.progress(pct, text=f"Processing segment {len(rows)} / ~{total_est} (t={segment.end:.2f}s)")
            if result.alert:
                banner_ph.error(f"POTENTIAL ALERT TRIGGERED · {st.session_state['lm_latest_event_text']}")
            else:
                banner_ph.info(st.session_state["lm_latest_event_text"])

            if st.session_state["lm_latest_frame_rgb"] is not None:
                frame_ph.image(st.session_state["lm_latest_frame_rgb"], caption=f"Live frame t={segment.end:.2f}s", width="stretch")

            if seg_idx % 2 == 0 or result.alert or seg_idx == start_idx:
                with timeline_ph.container():
                    st.markdown("#### Risk Score Timeline")
                    _render_timeline_plotly(rows, alert_th, chart_key=f"lm_timeline_live_{seg_idx}")
                with status_panel_ph.container():
                    _render_right_status_panel(
                        statuses=statuses_display,
                        scores=det_scores,
                        confs=det_confs,
                        fused_score=fused_val,
                        latest_alert=bool(result.alert),
                        latest_event_text=st.session_state["lm_latest_event_text"],
                        critical_th=alert_th,
                    )
                stages_ph.markdown(
                    _render_stage_checklist(readiness, "running", len(rows), st.session_state["lm_alerts_count"]),
                    unsafe_allow_html=True,
                )

        # Completed cleanly
        elapsed_s = float(st.session_state["lm_elapsed_s"]) + (time.perf_counter() - t_run_start)
        st.session_state["lm_elapsed_s"] = elapsed_s
        st.session_state["lm_status"] = "completed"
        rows = st.session_state["lm_rows"]
        max_fused = max((float(r["fused_score"]) for r in rows), default=0.0)
        alert_service.record_analysis_run(
            source=selected_source_label,
            total_segments=len(rows),
            duration_s=meta.duration_s,
            processing_s=round(elapsed_s, 3),
            alerts_raised=int(st.session_state["lm_alerts_count"]),
            max_fused_score=max_fused,
            detectors_active=[detector_display_label(s.name) for s in statuses_display if s.active],
            calibrated_v2=use_v2,
        )
        progress_ph.progress(1.0, text=f"Completed {len(rows)} segments in {elapsed_s:.2f}s")
        with timeline_ph.container():
            st.markdown("#### Risk Score Timeline")
            _render_timeline_plotly(rows, alert_th, chart_key=f"lm_timeline_done_{len(rows)}")
        with status_panel_ph.container():
            _render_right_status_panel(
                statuses=statuses_display,
                scores=st.session_state["lm_latest_scores"],
                confs=st.session_state["lm_latest_confs"],
                fused_score=float(st.session_state["lm_latest_fused"]),
                latest_alert=bool(st.session_state["lm_latest_alert"]),
                latest_event_text=f"Completed {len(rows)} segments · Alerts: {st.session_state['lm_alerts_count']}",
                critical_th=alert_th,
            )
        stages_ph.markdown(
            _render_stage_checklist(readiness, "completed", len(rows), st.session_state["lm_alerts_count"]),
            unsafe_allow_html=True,
        )
    except OSError as exc:
        st.session_state["lm_error"] = f"Video decoding failed: {exc}"
        st.session_state["lm_status"] = "stopped"
        banner_ph.error(st.session_state["lm_error"])

