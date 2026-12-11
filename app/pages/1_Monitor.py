"""Page 1: Live / Offline Video Monitor with per-detector bars, fused chart, and alert logging."""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any

for _p in (Path(__file__).resolve().parents[2], Path(__file__).resolve().parents[2] / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cv2
import pandas as pd
import streamlit as st
from app.alert_store import detector_display_label
from app.runner import (
    apply_crowd_override_dict,
    build_available_pipeline,
    iter_source_segments,
    iter_webcam_segments,
    load_tracks_for_source,
    log_alert_if_triggered,
    reset_pipeline,
)
from app.ui_common import (
    REPO_ROOT,
    detector_status_rows,
    get_app_config,
    get_sqlite_store,
    list_normal_clips,
    list_ucf_manifest_clips,
    list_umn_clips,
)
from scripts.run_demo_video import draw_frame_overlay

st.set_page_config(page_title="Monitor — Threat Detection", layout="wide")
st.title("1. Threat Monitor")
st.caption("Flags threat patterns for human review. Logs triggered alerts to outputs/alerts.db.")

cfg = get_app_config()
v2_model_yaml = REPO_ROOT / "outputs" / "results" / "crowd_v2_model.yaml"

with st.sidebar:
    st.header("Pipeline Options")
    use_v2_model = False
    if v2_model_yaml.exists():
        use_v2_model = st.checkbox(
            "Use calibrated crowd v2 weights (in memory)",
            value=False,
            help="Loads outputs/results/crowd_v2_model.yaml without modifying configs/default.yaml.",
        )
    default_hop = float(cfg.get("crowd", {}).get("eval_hop_s", 0.5))
    hop_s = st.slider("Sliding hop (seconds)", min_value=0.25, max_value=2.0, value=default_hop, step=0.25)

    st.divider()
    source_kind = st.radio(
        "Video Source",
        options=[
            "UMN clips",
            "UCF-Crime manifest",
            "Normal footage (data/raw/normal/)",
            "Upload video",
            "Webcam",
        ],
    )

runtime_cfg = apply_crowd_override_dict(cfg, v2_model_yaml) if use_v2_model else cfg
pipeline, statuses = build_available_pipeline(runtime_cfg)
store = get_sqlite_store(runtime_cfg)
alert_threshold = float(runtime_cfg["alerts"]["threshold"])

# Source selection UI
selected_path: Path | None = None
selected_source_label = ""
webcam_index: int | None = None
webcam_consent = False
max_webcam_segs = 30

if source_kind == "UMN clips":
    clips = list_umn_clips()
    if clips:
        names = [lbl for lbl, _ in clips]
        chosen = st.selectbox("Choose a UMN clip", options=names)
        selected_path = dict(clips)[chosen]
        selected_source_label = selected_path.as_posix()
    else:
        st.warning("No UMN clips found under data/raw/umn/clips/.")
elif source_kind == "UCF-Crime manifest":
    clips = list_ucf_manifest_clips()
    if clips:
        names = [lbl for lbl, _ in clips]
        chosen = st.selectbox("Choose a UCF-Crime sample clip", options=names)
        selected_path = dict(clips)[chosen]
        selected_source_label = selected_path.as_posix()
        st.info("Privacy reminder: Keep UCF-Crime footage strictly local; never share or show in slides.")
    else:
        st.warning("No readable clips found in data/manifests/ucf_crime_manifest.csv.")
elif source_kind == "Normal footage (data/raw/normal/)":
    clips = list_normal_clips()
    if clips:
        names = [lbl for lbl, _ in clips]
        chosen = st.selectbox("Choose a normal clip", options=names)
        selected_path = dict(clips)[chosen]
        selected_source_label = selected_path.as_posix()
    else:
        st.info("No normal clips found in data/raw/normal/ yet (see docs/DATASETS.md).")
elif source_kind == "Upload video":
    uploaded = st.file_uploader("Upload a video file (.mp4, .avi, .mov, .mkv)", type=["mp4", "avi", "mov", "mkv"])
    if uploaded is not None:
        tmp_dir = Path(tempfile.gettempdir()) / "threat_detection_uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_file = tmp_dir / uploaded.name
        if not tmp_file.exists() or tmp_file.stat().st_size != len(uploaded.getvalue()):
            tmp_file.write_bytes(uploaded.getvalue())
        selected_path = tmp_file
        selected_source_label = f"upload:{uploaded.name}"
else:
    col_cam1, col_cam2 = st.columns(2)
    with col_cam1:
        webcam_index = int(st.number_input("Webcam index", min_value=0, max_value=5, value=0, step=1))
    with col_cam2:
        max_webcam_segs = int(st.number_input("Max webcam segments per run", min_value=5, max_value=300, value=30, step=5))
    webcam_consent = st.checkbox("I have permission to record this camera")

st.subheader("Detector Status")
st.dataframe(detector_status_rows(statuses), width="stretch", hide_index=True)

if "monitor_running" not in st.session_state:
    st.session_state["monitor_running"] = False

btn_col1, btn_col2 = st.columns([1, 1])
can_start = (selected_path is not None) or (source_kind == "Webcam" and webcam_consent)
if source_kind == "Webcam" and not webcam_consent:
    st.warning("Check 'I have permission to record this camera' before starting webcam capture.")

if btn_col1.button("Start", type="primary", disabled=not can_start):
    st.session_state["monitor_running"] = True
if btn_col2.button("Stop"):
    st.session_state["monitor_running"] = False

banner_ph = st.empty()
top_left, top_right = st.columns([1.2, 1.0])
frame_ph = top_left.empty()
bar_ph = top_right.empty()
chart_ph = st.empty()
summary_ph = st.empty()

if st.session_state["monitor_running"] and can_start:
    reset_pipeline(pipeline)
    history: list[dict[str, Any]] = []
    fused_values: list[float] = []
    alert_count = 0

    try:
        if source_kind == "Webcam":
            assert webcam_index is not None
            seg_iter = iter_webcam_segments(webcam_index, runtime_cfg, max_segments=max_webcam_segs)
            source_name = f"webcam:{webcam_index}"
        else:
            assert selected_path is not None
            tracks_dir = REPO_ROOT / runtime_cfg.get("app", {}).get("tracks_dir", "data/processed/tracks")
            cached_tracks = load_tracks_for_source(selected_path, tracks_dir)
            seg_iter = iter_source_segments(
                selected_path,
                runtime_cfg,
                hop_seconds=hop_s,
                cached_tracks=cached_tracks,
            )
            source_name = selected_source_label

        for segment in seg_iter:
            if not st.session_state.get("monitor_running", False):
                break
            result = pipeline.process_segment(segment)
            det_scores = {o.name: float(o.score) for o in result.outputs}
            det_confs = {o.name: float(o.confidence) for o in result.outputs}
            fused_val = float(result.fused.score)
            fused_values.append(fused_val)

            if result.alert:
                alert_count += 1
                log_alert_if_triggered(store, source_name, segment, result)
                banner_ph.error(
                    f"ALERT — Fused threat score {fused_val:.3f} at t={result.timestamp:.2f}s (source: {source_name})"
                )
            else:
                banner_ph.success(f"Monitoring ({source_name}) — Fused score {fused_val:.3f} at t={result.timestamp:.2f}s")

            frame = segment.frames[-1] if segment.frames else None
            if frame is not None:
                annotated_bgr = draw_frame_overlay(
                    frame,
                    timestamp=result.timestamp,
                    detector_scores=det_scores,
                    confidence=max(det_confs.values(), default=0.0),
                    fused_score=fused_val,
                    alert=bool(result.alert),
                    history=fused_values,
                    alert_threshold=alert_threshold,
                )
                annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)
                frame_ph.image(annotated_rgb, caption=f"t={result.timestamp:.2f}s", width="stretch")

            bar_df = pd.DataFrame(
                [{"Detector": detector_display_label(k), "Score": v} for k, v in det_scores.items()]
            ).set_index("Detector")
            bar_ph.bar_chart(bar_df, height=260)

            history.append({"t (s)": round(result.timestamp, 2), "Fused Score": fused_val})
            hist_df = pd.DataFrame(history).set_index("t (s)")
            chart_ph.line_chart(hist_df, height=240)

        summary_ph.info(f"Completed {len(history)} segments | Alerts logged: {alert_count}")
    except OSError as exc:
        st.error(f"Could not read source: {exc}")
    finally:
        st.session_state["monitor_running"] = False

demo_dir = REPO_ROOT / cfg.get("app", {}).get("demo_out_dir", "outputs/demo")
demo_videos = sorted(demo_dir.glob("*_annotated.mp4")) if demo_dir.exists() else []
if demo_videos:
    with st.expander("Pre-rendered Annotated Demo Videos (outputs/demo/)"):
        vid_choice = st.selectbox("Select rendered video", options=[p.name for p in demo_videos])
        st.video(str(demo_dir / vid_choice))

