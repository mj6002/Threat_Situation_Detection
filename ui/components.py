"""Reusable UI cards, Lucide-style SVG icons, badges, and empty states."""
from __future__ import annotations

import html

import streamlit as st

_LUCIDE_SVGS: dict[str, str] = {
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "shield-alert": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="M12 8v4"/><path d="M12 16h.01"/>',
    "scan-eye": '<path d="M3 7V5a2 2 0 0 1 2-2h2"/><path d="M17 3h2a2 2 0 0 1 2 2v2"/><path d="M21 17v2a2 2 0 0 1-2 2h-2"/><path d="M7 21H5a2 2 0 0 1-2-2v-2"/><circle cx="12" cy="12" r="2"/><path d="M7 12c1.5-2.5 3.3-4 5-4s3.5 1.5 5 4c-1.5 2.5-3.3 4-5 4s-3.5-1.5-5-4z"/>',
    "users-round": '<path d="M18 21a8 8 0 0 0-16 0"/><circle cx="10" cy="8" r="5"/><path d="M22 20c0-3.37-2-6.5-4-8a5 5 0 0 0-.45-8.3"/>',
    "activity": '<polyline points="22 12 18 12 15 21 9 3 6 12 2 12"/>',
    "video": '<polygon points="23 7 16 12 23 17 23 7"/><rect x="1" y="5" width="15" height="14" rx="2" ry="2"/>',
    "bell": '<path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/>',
    "bar-chart": '<line x1="12" y1="20" x2="12" y2="10"/><line x1="18" y1="20" x2="18" y2="4"/><line x1="6" y1="20" x2="6" y2="16"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/>',
    "info": '<circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/>',
    "check-circle": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "alert-triangle": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
}


def lucide_icon(name: str, color: str = "#3B82F6", size: int = 16) -> str:
    """Return an inline SVG Lucide-style icon string."""
    body = _LUCIDE_SVGS.get(name, _LUCIDE_SVGS["shield"])
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="2" '
        f'stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">{body}</svg>'
    )


def status_badge_html(label: str, variant: str = "blue") -> str:
    """Return styled HTML pill badge (green | amber | red | blue | muted)."""
    safe = html.escape(label)
    return f'<span class="sv-badge sv-badge-{variant}">{safe}</span>'


def render_page_header(
    title: str,
    description: str,
    status_label: str = "System Operational",
    status_variant: str = "green",
    breadcrumb: str = "",
) -> None:
    """Render top Sentinel Vision header bar with status pill."""
    crumb_html = (
        f'<div style="font-size:0.74rem;color:#64748B;text-transform:uppercase;'
        f'letter-spacing:0.05em;margin-bottom:0.2rem;">{html.escape(breadcrumb)}</div>'
        if breadcrumb
        else ""
    )
    badge = status_badge_html(status_label, status_variant)
    st.markdown(
        f"""
        <div class="sv-page-header">
            <div>
                {crumb_html}
                <h1 class="sv-page-title">{html.escape(title)}</h1>
                <p class="sv-page-desc">{html.escape(description)}</p>
            </div>
            <div>{badge}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(
    label: str,
    value: str | int,
    subtitle: str,
    *,
    icon: str = "activity",
    accent: str = "#3B82F6",
) -> None:
    """Render one dark metric card matching the Sentinel Vision palette."""
    svg = lucide_icon(icon, color=accent, size=15)
    st.markdown(
        f"""
        <div class="sv-kpi-card">
            <div class="sv-kpi-label">{svg}<span>{html.escape(label)}</span></div>
            <div class="sv-kpi-value">{html.escape(str(value))}</div>
            <div class="sv-kpi-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer(
    text: str = "AI-assisted risk detection for human review. Alerts are indicators, not conclusions.",
) -> None:
    """Render compact ethics and review disclaimer banner."""
    icon = lucide_icon("info", color="#22D3EE", size=15)
    st.markdown(
        f"""
        <div class="sv-disclaimer" style="display:flex;align-items:center;gap:0.6rem;">
            {icon}
            <span>{html.escape(text)}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str, icon: str = "info") -> None:
    """Render an informative dark empty-state container."""
    svg = lucide_icon(icon, color="#64748B", size=22)
    st.markdown(
        f"""
        <div class="sv-card" style="text-align:center;padding:2rem 1.4rem;">
            <div style="display:inline-flex;margin-bottom:0.6rem;">{svg}</div>
            <div style="font-size:1rem;font-weight:600;color:#F1F5F9;margin-bottom:0.35rem;">{html.escape(title)}</div>
            <div style="font-size:0.86rem;color:#94A3B8;max-width:560px;margin:0 auto;">{html.escape(message)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

