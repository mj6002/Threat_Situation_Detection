"""Page 4: Incident review interface (Alert Centre) backed by SQLite."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from app.alert_store import VALID_STATUSES, detector_display_label
from services.alert_service import AlertService

from ui.components import (
    render_disclaimer,
    render_empty_state,
    render_page_header,
    status_badge_html,
)


def render_alert_centre_page(
    *,
    repo_root: Path,
    config: dict[str, Any],
    alert_service: AlertService,
) -> None:
    """Render Alert Centre with filters, risk color coding, detail view, and SQLite review actions."""
    critical_th = float(config["alerts"]["threshold"])
    render_page_header(
        "Alert Centre",
        f"Human review workspace backed by SQLite (Critical threshold >= {critical_th}, Elevated >= 0.35).",
        status_label="SQLite WAL Connected",
        status_variant="green",
        breadcrumb="Sentinel Vision / Alert Centre",
    )
    render_disclaimer(
        "Reviewers determine context. Alerts never automatically classify any person as an offender or guilty of wrongdoing."
    )

    all_rows = alert_service.list_enriched_alerts()

    # Filters row
    f1, f2, f3, f4 = st.columns(4)
    det_keys = sorted({r["detector"] for r in all_rows})
    with f1:
        cat_choice = st.selectbox(
            "Event Category",
            options=["All", *det_keys],
            format_func=lambda k: "All Categories" if k == "All" else detector_display_label(k),
        )
    with f2:
        status_choice = st.selectbox(
            "Review Status",
            options=["All", *VALID_STATUSES],
            format_func=lambda s: "All Statuses" if s == "All" else s.replace("_", " ").title(),
        )
    with f3:
        risk_choice = st.selectbox("Risk Level", options=["All", "Critical", "Elevated", "Normal"])
    with f4:
        filter_date = st.checkbox("Filter UTC Date", value=False)
        d_from: str | None = None
        d_to: str | None = None
        if filter_date:
            d1 = st.date_input("From Date", value=date(2026, 1, 1))
            d2 = st.date_input("To Date", value=date.today())
            d_from = d1.isoformat()
            d_to = d2.isoformat()

    filters: dict[str, Any] = {}
    if cat_choice != "All":
        filters["detector"] = cat_choice
    if status_choice != "All":
        filters["status"] = status_choice
    if risk_choice != "All":
        filters["risk_level"] = risk_choice
    if d_from:
        filters["date_from"] = d_from
    if d_to:
        filters["date_to"] = d_to

    filtered = alert_service.list_enriched_alerts(filters)

    if not filtered:
        render_empty_state(
            "No alerts match the selected filters",
            "Run a video in Live Monitoring or relax your filter criteria to inspect alerts.",
            icon="bell",
        )
        return

    # Colour-coded incident table
    table_df = pd.DataFrame(
        [
            {
                "Event ID": int(r["id"]),
                "Timestamp": r["created_at"],
                "Source": Path(str(r["source"])).name,
                "Event Category": r["detector_label"],
                "Risk Score": round(float(r["fused_score"]), 3),
                "Confidence": round(float(r["confidence"]), 3),
                "Risk Level": r["risk_level"],
                "Review Status": r["review_label"],
            }
            for r in filtered
        ]
    )

    def _style_risk(val: str) -> str:
        if val == "Critical":
            return "background-color: rgba(239, 68, 68, 0.22); color: #FCA5A5; font-weight: 600;"
        if val == "Elevated":
            return "background-color: rgba(245, 158, 11, 0.20); color: #FCD34D; font-weight: 600;"
        return "background-color: rgba(34, 197, 94, 0.16); color: #86EFAC; font-weight: 600;"

    styled_df = table_df.style.map(_style_risk, subset=["Risk Level"])
    st.dataframe(styled_df, width="stretch", hide_index=True)

    # Export CSV button
    csv_bytes = table_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Export Filtered Alerts CSV",
        data=csv_bytes,
        file_name="sentinel_alerts_export.csv",
        mime="text/csv",
    )

    st.markdown("---")
    st.markdown("#### Incident Inspection & Human Review")

    alert_ids = [int(r["id"]) for r in filtered]
    alert_map = {int(r["id"]): r for r in filtered}
    selected_id = st.selectbox(
        "Select Event ID to Inspect",
        options=alert_ids,
        format_func=lambda aid: (
            f"Event #{aid} · {alert_map[aid]['detector_label']} · "
            f"{alert_map[aid]['risk_level']} ({alert_map[aid]['fused_score']:.3f}) · "
            f"{Path(alert_map[aid]['source']).name}"
        ),
    )

    item = alert_map[int(selected_id)]
    lvl_variant = "red" if item["risk_level"] == "Critical" else ("amber" if item["risk_level"] == "Elevated" else "green")
    badge_risk = status_badge_html(item["risk_level"], lvl_variant)
    badge_rev = status_badge_html(item["review_label"], "blue" if item["status"] != "new" else "amber")

    d_left, d_right = st.columns([1.2, 1.0])
    with d_left:
        explanation_text = item["explanation"] or (
            f"Flagged by {item['detector_label']} on segment {item['segment_start']:.2f}-{item['segment_end']:.2f}s."
        )
        st.markdown(
            f"""
            <div class="sv-card">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.75rem;">
                    <strong style="font-size:1.05rem;color:#F1F5F9;">Event #{item['id']} Details</strong>
                    <div style="display:flex;gap:0.45rem;">{badge_risk}{badge_rev}</div>
                </div>
                <div style="font-size:0.84rem;color:#CBD5E1;line-height:1.75;">
                    <div><strong>Source Video:</strong> {item['source']}</div>
                    <div><strong>Video Timestamp Window:</strong> {item['segment_start']:.2f}s – {item['segment_end']:.2f}s</div>
                    <div><strong>Created (UTC):</strong> {item['created_at']}</div>
                    <div><strong>Detector Responsible:</strong> {item['detector_label']} (<code>{item['detector']}</code>)</div>
                    <div><strong>Detector Score / Fused Score:</strong> {item['score']:.3f} / <strong>{item['fused_score']:.3f}</strong></div>
                    <div><strong>Confidence:</strong> {item['confidence']:.3f}</div>
                    <div><strong>Detection Explanation:</strong> {explanation_text}</div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Reviewer Controls
        note_val = st.text_area(
            "Reviewer Notes",
            value=item.get("reviewer_note", ""),
            key=f"ac_note_{selected_id}",
            placeholder="Record operator observations, context, or reason for status...",
        )
        b1, b2, b3, b4 = st.columns(4)
        if b1.button("Mark Reviewed", type="primary", use_container_width=True, key=f"ac_rev_{selected_id}"):
            alert_service.update_review(selected_id, "confirmed", note_val)
            st.rerun()
        if b2.button("False Alarm", use_container_width=True, key=f"ac_fa_{selected_id}"):
            alert_service.update_review(selected_id, "false_alarm", note_val)
            st.rerun()
        if b3.button("Dismiss", use_container_width=True, key=f"ac_dis_{selected_id}"):
            alert_service.update_review(selected_id, "dismissed", note_val)
            st.rerun()
        if b4.button("Reset Review Status", use_container_width=True, key=f"ac_rst_{selected_id}"):
            alert_service.update_review(selected_id, "new", note_val)
            st.rerun()

    with d_right:
        st.markdown("**Evidence Frame**")
        ev_rel = item.get("evidence_path", "")
        ev_path = (repo_root / ev_rel) if ev_rel and not Path(ev_rel).is_absolute() else (Path(ev_rel) if ev_rel else None)
        if ev_path is not None and ev_path.exists():
            st.image(
                str(ev_path),
                caption=f"Captured at segment {item['segment_start']:.2f}-{item['segment_end']:.2f}s",
                width="stretch",
            )
        else:
            render_empty_state(
                "No captured frame stored",
                "Evidence thumbnails are captured automatically when alerts trigger during Live Monitoring.",
                icon="video",
            )

