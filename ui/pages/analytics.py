"""Page 5: Interactive Plotly Analytics using real SQLite alerts, run logs, and evaluation outputs."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
from typing import Any

import streamlit as st
from services.alert_service import AlertService, load_evaluation_artifacts

from ui.components import render_empty_state, render_kpi_card, render_page_header


def _dark_plotly_layout(fig: Any, title: str, height: int = 300) -> Any:
    fig.update_layout(
        title={"text": title, "font": {"size": 14, "color": "#F1F5F9"}},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0B1120",
        font={"color": "#94A3B8", "family": "Inter, sans-serif", "size": 12},
        height=height,
        margin={"l": 16, "r": 16, "t": 40, "b": 16},
        xaxis={"gridcolor": "#1E293B"},
        yaxis={"gridcolor": "#1E293B"},
    )
    return fig


def render_analytics_page(
    *,
    repo_root: Path,
    alert_service: AlertService,
) -> None:
    """Render Analytics page with Plotly charts grounded strictly in real persisted data."""
    render_page_header(
        "Analytics & Evaluation",
        "Incident distributions, processing telemetry, and held-out UMN benchmark evaluation metrics.",
        status_label="Real Metrics Only",
        status_variant="blue",
        breadcrumb="Sentinel Vision / Analytics",
    )

    kpis = alert_service.get_overview_kpis()
    alerts = alert_service.list_enriched_alerts()
    evals = load_evaluation_artifacts(repo_root)

    # Summary KPIs
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Videos Processed", kpis["videos_analysed"], f"{kpis['runs_completed']} Live Monitoring runs", icon="video", accent="#3B82F6")
    with m2:
        render_kpi_card("Total Potential Alerts", kpis["potential_alerts"], "Persisted in SQLite", icon="bell", accent="#F59E0B")
    with m3:
        by_det_summary = (
            f"Crowd {kpis['crowd_risk_indicators']} · "
            f"Risk {kpis['harassment_risk_indicators']} · "
            f"Viol {kpis['violence_indicators']}"
        )
        render_kpi_card("Events by Detector", kpis["potential_alerts"], by_det_summary, icon="cpu", accent="#22D3EE")
    with m4:
        avg_proc = f"{kpis['avg_processing_s']} s" if kpis["avg_processing_s"] is not None else "N/A"
        render_kpi_card("Avg Processing Time", avg_proc, "Measured across completed runs", icon="activity", accent="#22C55E")

    try:
        import plotly.graph_objects as go
    except ImportError:
        st.error("Plotly is required for Analytics charts. Install plotly via requirements.txt.")
        return

    st.markdown('<div style="height:0.65rem;"></div>', unsafe_allow_html=True)

    if not alerts:
        render_empty_state(
            "Insufficient live incident data for alert charts",
            "Process videos in Live Monitoring (e.g. UMN or UCF-Crime clips) to populate SQLite alerts, category counts, and risk score distributions.",
            icon="bar-chart",
        )
    else:
        c1, c2 = st.columns(2)
        with c1:
            counts = Counter(a["detector_label"] for a in alerts)
            fig_cat = go.Figure(
                go.Bar(
                    x=list(counts.keys()),
                    y=list(counts.values()),
                    marker_color=["#3B82F6", "#22D3EE", "#EF4444"][: len(counts)],
                    hovertemplate="%{x}: %{y} alerts<extra></extra>",
                )
            )
            _dark_plotly_layout(fig_cat, "1. Alerts by Category")
            st.plotly_chart(fig_cat, use_container_width=True, key="analytics_category_bar")

        with c2:
            scores = [float(a["fused_score"]) for a in alerts]
            fig_hist = go.Figure(
                go.Histogram(
                    x=scores,
                    nbinsx=10,
                    marker_color="#22D3EE",
                    hovertemplate="Score bin %{x}: %{y} alerts<extra></extra>",
                )
            )
            _dark_plotly_layout(fig_hist, "2. Risk Score Distribution")
            fig_hist.update_xaxes(range=[0, 1.0], title="Fused Risk Score")
            fig_hist.update_yaxes(title="Count")
            st.plotly_chart(fig_hist, use_container_width=True, key="analytics_score_hist")

        # Chart 3: Detection activity over time
        ordered = list(reversed(alerts))
        fig_time = go.Figure(
            go.Scatter(
                x=[a["created_at"] for a in ordered],
                y=[float(a["fused_score"]) for a in ordered],
                mode="lines+markers",
                line={"color": "#3B82F6", "width": 2},
                marker={"color": "#EF4444", "size": 8},
                text=[f"#{a['id']} {a['detector_label']} ({Path(a['source']).name})" for a in ordered],
                hovertemplate="%{text}<br>UTC: %{x}<br>Score: %{y:.3f}<extra></extra>",
            )
        )
        _dark_plotly_layout(fig_time, "3. Detection Activity Over Time", height=290)
        fig_time.update_yaxes(range=[0, 1.05], title="Fused Score")
        st.plotly_chart(fig_time, use_container_width=True, key="analytics_activity_time")

    # Charts 4 & 5 from genuine held-out UMN LOSO evaluation data
    st.markdown("---")
    st.markdown("#### Offline Benchmark Evaluation (UMN 3-Scene Leave-One-Scene-Out)")
    if "crowd_v2_eval" in evals:
        models_dict = evals["crowd_v2_eval"].get("models", {})
        if models_dict:
            names = []
            f1_vals = []
            recall_vals = []
            fa_vals = []
            for m_key, m_data in models_dict.items():
                mt = m_data.get("mean_test", {})
                lc = mt.get("low_conf_as_no_alert", {})
                names.append(m_key)
                f1_vals.append(float(lc.get("abnormal_f1", 0.0)))
                recall_vals.append(float(lc.get("abnormal_recall", 0.0)))
                fa_vals.append(float(mt.get("false_alarms_per_hour", 0.0)))

            e1, e2 = st.columns(2)
            with e1:
                fig_perf = go.Figure()
                fig_perf.add_trace(
                    go.Bar(name="Abnormal F1", x=names, y=f1_vals, marker_color="#3B82F6")
                )
                fig_perf.add_trace(
                    go.Bar(name="Abnormal Recall", x=names, y=recall_vals, marker_color="#22D3EE")
                )
                _dark_plotly_layout(fig_perf, "4. Detector Performance (Mean Held-Out UMN LOSO)")
                fig_perf.update_layout(barmode="group")
                fig_perf.update_yaxes(range=[0, 1.0])
                st.plotly_chart(fig_perf, use_container_width=True, key="analytics_detector_perf")

            with e2:
                fig_fa = go.Figure(
                    go.Bar(
                        x=names,
                        y=fa_vals,
                        marker_color=["#22C55E" if v < 100 else "#F59E0B" for v in fa_vals],
                        hovertemplate="%{x}: %{y:.2f} false alarms/hr<extra></extra>",
                    )
                )
                _dark_plotly_layout(fig_fa, "5. False Alarms per Hour (Normal Portions)")
                fig_fa.update_yaxes(title="False Alarms / Hour")
                st.plotly_chart(fig_fa, use_container_width=True, key="analytics_fa_hr")
        else:
            render_empty_state("Evaluation schema empty", "No model summaries found inside crowd_v2_eval.json.")
    else:
        render_empty_state(
            "No offline benchmark evaluation JSON present",
            "Run scripts/eval_crowd_v2.py on UMN clips to display held-out F1 and false-alarm-per-hour charts.",
            icon="bar-chart",
        )

