"""Design tokens, typography, and enterprise dark CSS for Sentinel Vision."""
from __future__ import annotations

import streamlit as st

COLORS = {
    "bg_main": "#0B1120",
    "bg_sidebar": "#080E1A",
    "bg_card": "#111C2F",
    "bg_elevated": "#17243A",
    "border": "#24344D",
    "blue": "#3B82F6",
    "cyan": "#22D3EE",
    "green": "#22C55E",
    "amber": "#F59E0B",
    "red": "#EF4444",
    "text_primary": "#F1F5F9",
    "text_secondary": "#94A3B8",
    "text_muted": "#64748B",
}


def inject_theme_css() -> None:
    """Inject Sentinel Vision dark UI stylesheet."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: #F1F5F9;
        }

        [data-testid="stAppViewContainer"] {
            background-color: #0B1120;
        }

        [data-testid="stSidebar"] {
            background-color: #080E1A;
            border-right: 1px solid #24344D;
        }

        [data-testid="stHeader"] {
            background-color: rgba(11, 17, 32, 0.85);
            border-bottom: 1px solid #1E293B;
        }

        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
            max-width: 1440px;
        }

        /* Sentinel Cards */
        .sv-card {
            background-color: #111C2F;
            border: 1px solid #24344D;
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.25);
            margin-bottom: 0.9rem;
        }

        .sv-card-elevated {
            background-color: #17243A;
            border: 1px solid #24344D;
            border-radius: 14px;
            padding: 1.1rem 1.2rem;
            box-shadow: 0 4px 18px rgba(0, 0, 0, 0.25);
            margin-bottom: 0.9rem;
        }

        .sv-kpi-card {
            background-color: #111C2F;
            border: 1px solid #24344D;
            border-radius: 14px;
            padding: 1rem 1.15rem;
            box-shadow: 0 4px 16px rgba(0, 0, 0, 0.22);
            height: 100%;
        }

        .sv-kpi-label {
            font-size: 0.78rem;
            font-weight: 500;
            color: #94A3B8;
            letter-spacing: 0.02em;
            text-transform: uppercase;
            margin-bottom: 0.45rem;
            display: flex;
            align-items: center;
            gap: 0.45rem;
        }

        .sv-kpi-value {
            font-size: 1.75rem;
            font-weight: 700;
            color: #F1F5F9;
            line-height: 1.15;
        }

        .sv-kpi-sub {
            font-size: 0.76rem;
            color: #64748B;
            margin-top: 0.35rem;
        }

        /* Header Banner */
        .sv-page-header {
            background: linear-gradient(135deg, #111C2F 0%, #17243A 100%);
            border: 1px solid #24344D;
            border-radius: 14px;
            padding: 1.1rem 1.35rem;
            margin-bottom: 1.15rem;
            display: flex;
            justify-content: space-between;
            align-items: center;
            gap: 1rem;
            flex-wrap: wrap;
        }

        .sv-page-title {
            font-size: 1.38rem;
            font-weight: 700;
            color: #F1F5F9;
            margin: 0;
        }

        .sv-page-desc {
            font-size: 0.88rem;
            color: #94A3B8;
            margin: 0.2rem 0 0 0;
        }

        /* Status Badges */
        .sv-badge {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            padding: 0.22rem 0.65rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.01em;
            border: 1px solid transparent;
        }

        .sv-badge-green {
            background: rgba(34, 197, 94, 0.14);
            color: #22C55E;
            border-color: rgba(34, 197, 94, 0.35);
        }

        .sv-badge-amber {
            background: rgba(245, 158, 11, 0.14);
            color: #F59E0B;
            border-color: rgba(245, 158, 11, 0.35);
        }

        .sv-badge-red {
            background: rgba(239, 68, 68, 0.16);
            color: #EF4444;
            border-color: rgba(239, 68, 68, 0.4);
        }

        .sv-badge-blue {
            background: rgba(59, 130, 246, 0.15);
            color: #3B82F6;
            border-color: rgba(59, 130, 246, 0.35);
        }

        .sv-badge-muted {
            background: rgba(100, 116, 139, 0.16);
            color: #94A3B8;
            border-color: rgba(100, 116, 139, 0.35);
        }

        .sv-disclaimer {
            background-color: rgba(59, 130, 246, 0.08);
            border: 1px solid rgba(59, 130, 246, 0.28);
            border-radius: 12px;
            padding: 0.72rem 1rem;
            font-size: 0.83rem;
            color: #CBD5E1;
            margin-top: 0.65rem;
            margin-bottom: 0.65rem;
        }

        /* Navigation Buttons inside Sidebar */
        [data-testid="stSidebar"] .stButton > button {
            width: 100%;
            justify-content: flex-start;
            text-align: left;
            border-radius: 10px;
            padding: 0.55rem 0.85rem;
            font-weight: 500;
            font-size: 0.88rem;
            border: 1px solid transparent;
            background-color: transparent;
            color: #94A3B8;
            transition: all 0.15s ease;
        }

        [data-testid="stSidebar"] .stButton > button:hover {
            background-color: #111C2F;
            color: #F1F5F9;
            border-color: #24344D;
        }

        [data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background-color: #17243A;
            color: #F1F5F9;
            border: 1px solid #3B82F6;
        }

        /* Main Buttons & Containers */
        .stButton > button[kind="primary"] {
            background-color: #3B82F6;
            border: 1px solid #3B82F6;
            color: #FFFFFF;
            border-radius: 10px;
            font-weight: 600;
        }

        .stButton > button[kind="secondary"] {
            background-color: #17243A;
            border: 1px solid #24344D;
            color: #F1F5F9;
            border-radius: 10px;
        }

        div[data-testid="stExpander"] {
            background-color: #111C2F;
            border: 1px solid #24344D;
            border-radius: 12px;
        }

        div[data-testid="stDataFrame"] {
            border: 1px solid #24344D;
            border-radius: 12px;
            overflow: hidden;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

