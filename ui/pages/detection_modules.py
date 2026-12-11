"""Page 3: Detailed cards and interactive verification for the three threat detectors."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st
from services.alert_service import load_evaluation_artifacts
from services.pipeline_service import (
    describe_detector_output,
    get_pipeline_readiness,
    run_synthetic_risk_check,
)

from ui.components import (
    lucide_icon,
    render_disclaimer,
    render_page_header,
    status_badge_html,
)


def _render_module_card_header(icon_name: str, title: str, badge_label: str, badge_variant: str, accent: str) -> str:
    svg = lucide_icon(icon_name, color=accent, size=20)
    badge = status_badge_html(badge_label, badge_variant)
    return (
        f'<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.75rem;">'
        f'<div style="display:flex;align-items:center;gap:0.6rem;">'
        f'<div style="background:#17243A;border:1px solid #24344D;border-radius:10px;padding:0.45rem;display:flex;">{svg}</div>'
        f'<span style="font-size:1.03rem;font-weight:700;color:#F1F5F9;">{title}</span>'
        f'</div>{badge}</div>'
    )


def render_detection_modules_page(
    *,
    repo_root: Path,
    config: dict[str, Any],
) -> None:
    """Render Detection Modules page with honest live status and interactive inspection."""
    render_page_header(
        "Detection Modules",
        "Technical architecture, operational status, and parameter inspection across all three threat detectors.",
        status_label="3 Contract Modules",
        status_variant="blue",
        breadcrumb="Sentinel Vision / Detection Modules",
    )
    render_disclaimer("Every detector implements Segment -> DetectorOutput(name, score in [0, 1], confidence in [0, 1], meta).")

    readiness = {r["stage"]: r for r in get_pipeline_readiness(config, repo_root)}
    evals = load_evaluation_artifacts(repo_root)

    latest_scores = st.session_state.get("lm_latest_scores", {})
    latest_confs = st.session_state.get("lm_latest_confs", {})

    col1, col2, col3 = st.columns(3)

    # CARD 1: Violence / Abuse Detection
    with col1:
        v_ready = readiness["Violence / Abuse"]["status"] == "Ready"
        v_badge = ("Active", "green") if v_ready else ("In Development", "amber")
        v_score = f"{latest_scores['violence']:.3f}" if "violence" in latest_scores else "—"
        v_conf = f"{latest_confs['violence']:.3f}" if "violence" in latest_confs else "—"
        v_hdr = _render_module_card_header("shield-alert", "Violence / Abuse Detection", v_badge[0], v_badge[1], "#EF4444")
        st.markdown(
            f"""
            <div class="sv-card">
                {v_hdr}
                <p style="font-size:0.84rem;color:#94A3B8;min-height:46px;">
                    Identifies potentially violent actions and interactions using video-based action recognition.
                </p>
                <div style="font-size:0.8rem;color:#CBD5E1;line-height:1.7;">
                    <div><strong>Module Status:</strong> {readiness["Violence / Abuse"]["detail"]}</div>
                    <div><strong>Technique:</strong> Spatiotemporal action classification</div>
                    <div><strong>Input:</strong> {config["sampling"]["frames_per_segment"]} BGR frames @ every {config["sampling"]["every_seconds"]}s</div>
                    <div><strong>Latest Score / Conf:</strong> {v_score} / {v_conf}</div>
                    <div><strong>Output:</strong> {"Ready" if v_ready else "Unavailable (Owner A stub)"}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("View Details · Violence / Abuse"):
            st.markdown(
                """
                - **Contract Key**: `violence` (`src/threat_detection/detectors/violence.py`)
                - **Owner**: Manan Jain (Role A)
                - **Current State**: Interface defined (`ViolenceDetector(Detector)`), raising `NotImplementedError` until model training (`models/violence_lr.joblib`) is completed.
                - **UI Behaviour**: Honestly stays inactive in `ThreatPipeline` fusion (`fusion.weights.violence: 1.0`) without fabricating predictions.
                """
            )

    # CARD 2: Harassment-Risk Interaction Detection
    with col2:
        r_status = readiness["Risk-pattern"]["status"]
        r_badge = ("Ready (Rule Engine)", "blue") if r_status == "Awaiting Tracks" else ("Active", "green")
        r_score = f"{latest_scores['harassment_risk']:.3f}" if "harassment_risk" in latest_scores else "—"
        r_conf = f"{latest_confs['harassment_risk']:.3f}" if "harassment_risk" in latest_confs else "—"
        r_hdr = _render_module_card_header("scan-eye", "Harassment-Risk Interaction", r_badge[0], r_badge[1], "#22D3EE")
        hr_cfg = config.get("harassment_risk", {})
        st.markdown(
            f"""
            <div class="sv-card">
                {r_hdr}
                <p style="font-size:0.84rem;color:#94A3B8;min-height:46px;">
                    Analyses person tracking, pose and movement patterns to identify potentially concerning interaction patterns.
                </p>
                <div style="font-size:0.8rem;color:#CBD5E1;line-height:1.7;">
                    <div><strong>Module Status:</strong> {readiness["Risk-pattern"]["detail"]}</div>
                    <div><strong>Rule Logic:</strong> Noisy-OR across 3 height-normalised rules</div>
                    <div><strong>Tracking Features:</strong> Approach speed, angular span, follow axis</div>
                    <div><strong>Triggered Rule / Score:</strong> {r_score} (conf {r_conf})</div>
                </div>
                <div style="margin-top:0.55rem;padding:0.45rem 0.65rem;background:rgba(245,158,11,0.1);border:1px solid rgba(245,158,11,0.3);border-radius:8px;font-size:0.75rem;color:#FBBF24;">
                    Risk indicators do not establish that harassment has occurred.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("View Details · Risk-Pattern Rules"):
            st.markdown(
                f"""
                - **Contract Key**: `harassment_risk` (UI label: **Risk-pattern**, `src/threat_detection/detectors/harassment.py`)
                - **Rule 1 (`rapid_approach`)**: High relative closing rate (`>= {hr_cfg.get('approach_min_closing_speed', 0.35)} H/s`) AND small final separation (`<= {hr_cfg.get('approach_max_final_dist_h', 1.35)} H`).
                - **Rule 2 (`surrounding`)**: `>= {hr_cfg.get('surround_min_count', 3)}` neighbours within `{hr_cfg.get('surround_radius_h', 1.85)} H` spanning `> {hr_cfg.get('surround_min_coverage_deg', 195.0)} deg` for `>= {hr_cfg.get('surround_min_frames', 4)}` frames (rejecting walking lines).
                - **Rule 3 (`retreat_and_follow`)**: Aligned retreat/follow velocities (`cos >= {hr_cfg.get('follow_min_cos', 0.75)}`, speed `>= {hr_cfg.get('follow_min_speed_h_s', 0.25)} H/s`) sustained for `>= {hr_cfg.get('follow_min_consecutive', 6)}` consecutive steps.
                - **Note**: Real video tracking (`detection/` + `tracking/`) is owned by Role A and not yet implemented; raw videos without cached tracks show this module as awaiting tracks.
                """
            )

    # CARD 3: Stampede-Prone Crowd Conditions
    with col3:
        c_score = f"{latest_scores['crowd']:.3f}" if "crowd" in latest_scores else "—"
        c_conf = f"{latest_confs['crowd']:.3f}" if "crowd" in latest_confs else "—"
        c_hdr = _render_module_card_header("users-round", "Stampede-Prone Crowd", "Active & Verified", "green", "#22C55E")
        crowd_cfg = config.get("crowd", {})
        st.markdown(
            f"""
            <div class="sv-card">
                {c_hdr}
                <p style="font-size:0.84rem;color:#94A3B8;min-height:46px;">
                    Analyses crowd density proxies and optical flow to identify potentially unsafe crowd conditions.
                </p>
                <div style="font-size:0.8rem;color:#CBD5E1;line-height:1.7;">
                    <div><strong>Density / Moving Proxy:</strong> Active pixel fraction (`>= {crowd_cfg.get('min_speed_px_s', 5.0)} px/s`)</div>
                    <div><strong>Movement Intensity:</strong> Optical speed + temporal motion energy</div>
                    <div><strong>Optical Flow:</strong> Farneback (levels={crowd_cfg.get('levels', 3)}, winsize={crowd_cfg.get('winsize', 15)})</div>
                    <div><strong>Latest Score / Conf:</strong> {c_score} / {c_conf}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("View Details · Crowd & Stampede Analysis"):
            st.markdown(
                f"""
                - **Contract Key**: `crowd` (`src/threat_detection/detectors/crowd.py`)
                - **6 Extracted Features**: `speed` (px/s), `speed_rise` (z-score vs calm rolling baseline), `divergence` (Gaussian-smoothed `du/dx + dv/dy > 0`), `direction_entropy` ({crowd_cfg.get('entropy_bins', 12)}-bin Shannon entropy), `motion_energy` (`absdiff / dt`), and `motion_energy_rise`.
                - **Calm Baseline Update**: Rolling deque (`window={crowd_cfg.get('baseline_window', 20)}`, `warmup={crowd_cfg.get('warmup_segments', 4)}`), updated only while segment score `< {crowd_cfg.get('baseline_update_max_score', 0.5)}`.
                """
            )
            if "crowd_v2_eval" in evals:
                gt = evals["crowd_v2_eval"].get("models", {}).get("grid_tuned", {}).get("mean_test", {})
                abn_f1 = gt.get("low_conf_as_no_alert", {}).get("abnormal_f1")
                fa_hr = gt.get("false_alarms_per_hour")
                if abn_f1 is not None and fa_hr is not None:
                    st.info(f"Verified UMN LOSO (`grid_tuned`): Abnormal F1 = {abn_f1:.3f}, False Alarms/hr = {fa_hr:.2f} (~122x below speed-only baseline).")

    # Interactive Synthetic Verification Harness for RiskPatternDetector
    st.markdown("---")
    st.markdown("#### Interactive Verification: Risk-Pattern Rule Engine (Synthetic Track Benchmark)")
    st.caption(
        "Because Role A's live person tracking is still in development, you can inspect RiskPatternDetector directly on the 7 deterministic contract track scenarios."
    )
    scen_map = {
        "passing": "(a) Two people walking past each other (Expected: LOW)",
        "rapid_approach": "(b) One person rapidly approaching another (Expected: HIGH)",
        "surrounding": "(c) Three+ people forming a ring around one (Expected: HIGH)",
        "retreat_follow": "(d) One person retreating while another follows (Expected: HIGH)",
        "single_person": "(e) Single person walking alone (Expected: LOW)",
        "no_tracks": "(f) No tracks present (Expected: LOW, conf=0)",
        "group_walking": "(g) Four people walking abreast together (Expected: LOW guard)",
    }
    s_col1, s_col2 = st.columns([2.2, 1.0])
    with s_col1:
        chosen_scen = st.selectbox("Synthetic Track Scenario", options=list(scen_map.keys()), format_func=lambda k: scen_map[k])
    with s_col2:
        st.markdown('<div style="height:1.72rem;"></div>', unsafe_allow_html=True)
        run_check = st.button("Evaluate Synthetic Tracks", type="primary", use_container_width=True)

    if run_check:
        out = run_synthetic_risk_check(chosen_scen, config)
        m = out.meta or {}
        st.markdown(
            f"""
            <div class="sv-card-elevated">
                <div style="display:flex;justify-content:space-between;align-items:center;">
                    <strong style="color:#F1F5F9;">{scen_map[chosen_scen]}</strong>
                    {status_badge_html("HIGH RISK PATTERN" if out.score >= 0.6 else "LOW RISK", "red" if out.score >= 0.6 else "green")}
                </div>
                <div style="margin-top:0.5rem;font-size:0.84rem;color:#CBD5E1;">
                    Score: <strong>{out.score:.3f}</strong> · Confidence: <strong>{out.confidence:.3f}</strong> · {describe_detector_output(out)}
                </div>
                <div style="margin-top:0.35rem;font-size:0.78rem;color:#94A3B8;">
                    Rule sub-scores: {m.get('rule_scores', {})} | Rules fired: {m.get('rules_fired', [])} | Involved IDs: {m.get('involved_ids', [])}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

