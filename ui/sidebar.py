"""Professional dark sidebar with Sentinel Vision brand, navigation, and readiness."""
from __future__ import annotations

from typing import Any

import streamlit as st

from ui.components import lucide_icon, status_badge_html

NAV_PAGES: tuple[dict[str, str], ...] = (
    {"key": "Overview", "label": "Overview", "icon": "activity"},
    {"key": "Live Monitoring", "label": "Live Monitoring", "icon": "video"},
    {"key": "Detection Modules", "label": "Detection Modules", "icon": "cpu"},
    {"key": "Alert Centre", "label": "Alert Centre", "icon": "bell"},
    {"key": "Analytics", "label": "Analytics", "icon": "bar-chart"},
    {"key": "How It Works", "label": "How It Works", "icon": "shield"},
    {"key": "About Project", "label": "About Project", "icon": "info"},
)


def render_sidebar(
    current_page: str,
    readiness_rows: list[dict[str, Any]],
    *,
    is_processing: bool = False,
) -> str:
    """Render the Sentinel Vision navigation sidebar and return selected page key."""
    with st.sidebar:
        logo = lucide_icon("shield-alert", color="#22D3EE", size=24)
        st.markdown(
            f"""
            <div style="padding:0.4rem 0.2rem 1rem 0.2rem;border-bottom:1px solid #24344D;margin-bottom:0.9rem;">
                <div style="display:flex;align-items:center;gap:0.6rem;">
                    <div style="background:#17243A;border:1px solid #24344D;border-radius:10px;padding:0.45rem;display:flex;">
                        {logo}
                    </div>
                    <div>
                        <div style="font-size:1.06rem;font-weight:700;color:#F1F5F9;line-height:1.15;">Sentinel Vision</div>
                        <div style="font-size:0.72rem;color:#94A3B8;">Safety Intelligence</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            '<div style="font-size:0.7rem;color:#64748B;text-transform:uppercase;'
            'letter-spacing:0.06em;margin-bottom:0.35rem;padding-left:0.25rem;">Navigation</div>',
            unsafe_allow_html=True,
        )

        selected = current_page
        for idx, item in enumerate(NAV_PAGES, start=1):
            is_active = item["key"] == current_page
            btn_type = "primary" if is_active else "secondary"
            if st.button(f"{idx}. {item['label']}", key=f"nav_{item['key']}", type=btn_type, use_container_width=True):
                selected = item["key"]
                st.session_state["current_page"] = selected
                st.rerun()

        st.markdown('<div style="border-top:1px solid #24344D;margin:0.95rem 0;"></div>', unsafe_allow_html=True)
        st.markdown(
            '<div style="font-size:0.7rem;color:#64748B;text-transform:uppercase;'
            'letter-spacing:0.06em;margin-bottom:0.45rem;padding-left:0.25rem;">System Status</div>',
            unsafe_allow_html=True,
        )

        proc_badge = (
            status_badge_html("Analysing Video", "amber")
            if is_processing
            else status_badge_html("Ready / Idle", "green")
        )
        ready_count = sum(1 for r in readiness_rows if str(r["status"]).startswith("Ready"))
        total_count = len(readiness_rows)
        pct = round((ready_count / max(1, total_count)) * 100)

        st.markdown(
            f"""
            <div style="background:#111C2F;border:1px solid #24344D;border-radius:12px;padding:0.75rem 0.85rem;">
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.55rem;">
                    <span style="font-size:0.78rem;color:#94A3B8;">Engine</span>
                    {proc_badge}
                </div>
                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.35rem;">
                    <span style="font-size:0.78rem;color:#94A3B8;">Pipeline Readiness</span>
                    <span style="font-size:0.78rem;font-weight:600;color:#F1F5F9;">{ready_count}/{total_count} ({pct}%)</span>
                </div>
                <div style="background:#0B1120;border-radius:999px;height:6px;overflow:hidden;border:1px solid #24344D;">
                    <div style="width:{pct}%;background:#3B82F6;height:100%;"></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div style="margin-top:0.95rem;padding:0.55rem 0.4rem 0 0.4rem;font-size:0.72rem;color:#64748B;line-height:1.45;">
                <div><strong style="color:#94A3B8;">Version:</strong> Sentinel Vision v2.0</div>
                <div>MBM University, Jodhpur</div>
                <div>Human-Review Decision Aid</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    return selected

