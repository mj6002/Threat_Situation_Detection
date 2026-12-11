"""Page 1: Command-center Overview Dashboard."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from scripts.check_all import run_all_checks
from services.alert_service import AlertService

from ui.components import (
    render_disclaimer,
    render_empty_state,
    render_kpi_card,
    render_page_header,
    status_badge_html,
)


def _render_activity_timeline(alerts: list[dict[str, Any]]) -> None:
    if not alerts:
        render_empty_state(
            "No detection activity yet",
            "Process a clip in Live Monitoring to populate real segment scores and alert timestamps.",
            icon="activity",
        )
        return

    try:
        import plotly.graph_objects as go
    except ImportError:
        df = pd.DataFrame(
            [{"Timestamp": a["created_at"], "Risk Score": float(a["fused_score"])} for a in reversed(alerts)]
        ).set_index("Timestamp")
        st.line_chart(df, height=230)
        return

    ordered = list(reversed(alerts))
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[a["created_at"] for a in ordered],
            y=[float(a["fused_score"]) for a in ordered],
            mode="lines+markers",
            name="Fused Risk Score",
            line={"color": "#3B82F6", "width": 2.2},
            marker={"color": "#22D3EE", "size": 7},
            text=[f"{a['detector_label']} | {Path(a['source']).name}" for a in ordered],
            hovertemplate="%{text}<br>Time: %{x}<br>Risk: %{y:.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0B1120",
        font={"color": "#94A3B8", "family": "Inter, sans-serif", "size": 12},
        height=240,
        margin={"l": 12, "r": 12, "t": 12, "b": 12},
        yaxis={"range": [0, 1.05], "gridcolor": "#1E293B", "title": "Risk Score"},
        xaxis={"gridcolor": "#1E293B", "title": "Logged Time (UTC)"},
    )
    st.plotly_chart(fig, use_container_width=True, key="overview_activity_timeline")


def render_overview_page(
    *,
    repo_root: Path,
    config: dict[str, Any],
    alert_service: AlertService,
    readiness_rows: list[dict[str, Any]],
) -> None:
    """Render the Sentinel Vision command-center overview."""
    render_page_header(
        "Welcome to Sentinel Vision",
        "AI-powered threat situation monitoring for human-in-the-loop safety review.",
        status_label="Command Center Active",
        status_variant="green",
        breadcrumb="Sentinel Vision / Overview",
    )

    top_left, top_right = st.columns([3.5, 1.2])
    with top_left:
        render_disclaimer()
    with top_right:
        st.markdown('<div style="height:0.55rem;"></div>', unsafe_allow_html=True)
        if st.button("Start New Analysis", type="primary", use_container_width=True, key="overview_start_btn"):
            st.session_state["current_page"] = "Live Monitoring"
            st.rerun()

    kpis = alert_service.get_overview_kpis()
    alerts = alert_service.list_enriched_alerts()
    runs = alert_service.list_analysis_runs(limit=8)

    k1, k2, k3, k4, k5 = st.columns(5)
    with k1:
        render_kpi_card(
            "Videos Analysed",
            kpis["videos_analysed"],
            f"{kpis['runs_completed']} logged run(s)",
            icon="video",
            accent="#3B82F6",
        )
    with k2:
        render_kpi_card(
            "Potential Alerts",
            kpis["potential_alerts"],
            f"{kpis['pending_review']} pending review",
            icon="bell",
            accent="#F59E0B",
        )
    with k3:
        render_kpi_card(
            "Violence Indicators",
            kpis["violence_indicators"],
            "Action recognition flag(s)",
            icon="shield-alert",
            accent="#EF4444",
        )
    with k4:
        render_kpi_card(
            "Harassment-Risk",
            kpis["harassment_risk_indicators"],
            "Risk-pattern rule flag(s)",
            icon="scan-eye",
            accent="#22D3EE",
        )
    with k5:
        render_kpi_card(
            "Crowd-Risk",
            kpis["crowd_risk_indicators"],
            "Optical-flow stampede flag(s)",
            icon="users-round",
            accent="#22C55E",
        )

    st.markdown('<div style="height:0.75rem;"></div>', unsafe_allow_html=True)
    left_col, right_col = st.columns([1.35, 1.0])

    with left_col:
        st.markdown("#### Detection Activity Timeline")
        _render_activity_timeline(alerts)

        st.markdown("#### Recent Analysis Activity")
        if runs:
            run_df = pd.DataFrame(
                [
                    {
                        "Time (UTC)": r["created_at"],
                        "Source": Path(str(r["source"])).name,
                        "Segments": int(r["total_segments"]),
                        "Max Risk": round(float(r["max_fused_score"]), 3),
                        "Alerts": int(r["alerts_raised"]),
                        "Proc (s)": round(float(r["processing_s"]), 2),
                    }
                    for r in runs
                ]
            )
            st.dataframe(run_df, width="stretch", hide_index=True)
        else:
            render_empty_state(
                "No recent video processing runs recorded",
                "Run a video in Live Monitoring to log segment durations, processing time, and peak threat scores.",
                icon="video",
            )

    with right_col:
        st.markdown("#### System Health & Pipeline Readiness")
        checks = run_all_checks(repo_root)
        pass_n = sum(1 for c in checks if c["status"] == "PASS")
        warn_n = sum(1 for c in checks if c["status"] == "WARN")
        fail_n = sum(1 for c in checks if c["status"] == "FAIL")

        st.markdown(
            f"""
            <div class="sv-card">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.65rem;">
                    <span style="font-weight:600;color:#F1F5F9;">Environment Diagnostics</span>
                    <div style="display:flex;gap:0.4rem;">
                        {status_badge_html(f"PASS {pass_n}", "green")}
                        {status_badge_html(f"WARN {warn_n}", "amber")}
                        {status_badge_html(f"FAIL {fail_n}", "red" if fail_n else "muted")}
                    </div>
                </div>
                <div style="font-size:0.82rem;color:#94A3B8;">
                    Active sampling: {config['sampling']['frames_per_segment']} frames @ every {config['sampling']['every_seconds']}s
                    | Fusion: {config['fusion']['mode']} | Alert threshold: {config['alerts']['threshold']}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        readiness_df = pd.DataFrame(
            [{"Stage": r["stage"], "Status": r["status"], "Detail": r["detail"]} for r in readiness_rows]
        )
        st.dataframe(readiness_df, width="stretch", hide_index=True)

        st.markdown("#### Recent Alerts")
        if alerts:
            for item in alerts[:5]:
                lvl = item["risk_level"]
                variant = "red" if lvl == "Critical" else ("amber" if lvl == "Elevated" else "green")
                badge = status_badge_html(lvl, variant)
                st.markdown(
                    f"""
                    <div class="sv-card" style="padding:0.75rem 0.95rem;margin-bottom:0.55rem;">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <span style="font-weight:600;font-size:0.86rem;color:#F1F5F9;">
                                #{item['id']} · {item['detector_label']} · {Path(item['source']).name}
                            </span>
                            {badge}
                        </div>
                        <div style="font-size:0.77rem;color:#94A3B8;margin-top:0.25rem;">
                            Segment {item['segment_start']:.1f}–{item['segment_end']:.1f}s | Score {item['fused_score']:.3f} | Status: {item['review_label']}
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            render_empty_state(
                "No alerts logged yet",
                "Alerts generated during Live Monitoring appear here for quick triage.",
                icon="bell",
            )

