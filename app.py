"""Sentinel Vision — Main Streamlit Application Entrypoint."""
from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
_SRC_DIR = _REPO_ROOT / "src"
for _p in (str(_REPO_ROOT), str(_SRC_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import streamlit as st
from app.runner import load_config
from services.alert_service import AlertService
from services.pipeline_service import get_pipeline_readiness
from ui.pages.about import render_about_page
from ui.pages.alert_centre import render_alert_centre_page
from ui.pages.analytics import render_analytics_page
from ui.pages.detection_modules import render_detection_modules_page
from ui.pages.how_it_works import render_how_it_works_page
from ui.pages.live_monitoring import render_live_monitoring_page
from ui.pages.overview import render_overview_page
from ui.sidebar import render_sidebar
from ui.theme import inject_theme_css

st.set_page_config(
    page_title="Sentinel Vision — Threat Situation Detection",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource
def _cached_config() -> dict:
    return load_config(_REPO_ROOT / "configs" / "default.yaml")


@st.cache_resource
def _cached_alert_service(db_path: str, critical_th: float) -> AlertService:
    return AlertService(db_path=db_path, critical_threshold=critical_th)


def main() -> None:
    """Render Sentinel Vision dark multipage monitoring platform."""
    inject_theme_css()

    if "current_page" not in st.session_state:
        st.session_state["current_page"] = "Overview"

    config = _cached_config()
    app_cfg = config.get("app", {})
    db_path = (_REPO_ROOT / Path(app_cfg.get("db_path", "outputs/alerts.db"))).as_posix()
    critical_th = float(config.get("alerts", {}).get("threshold", 0.6))

    alert_service = _cached_alert_service(db_path, critical_th)
    readiness_rows = get_pipeline_readiness(config, _REPO_ROOT)
    is_processing = st.session_state.get("lm_status") == "running"

    page = render_sidebar(
        str(st.session_state["current_page"]),
        readiness_rows,
        is_processing=is_processing,
    )

    if page == "Overview":
        render_overview_page(
            repo_root=_REPO_ROOT,
            config=config,
            alert_service=alert_service,
            readiness_rows=readiness_rows,
        )
    elif page == "Live Monitoring":
        render_live_monitoring_page(
            repo_root=_REPO_ROOT,
            config=config,
            alert_service=alert_service,
        )
    elif page == "Detection Modules":
        render_detection_modules_page(
            repo_root=_REPO_ROOT,
            config=config,
        )
    elif page == "Alert Centre":
        render_alert_centre_page(
            repo_root=_REPO_ROOT,
            config=config,
            alert_service=alert_service,
        )
    elif page == "Analytics":
        render_analytics_page(
            repo_root=_REPO_ROOT,
            alert_service=alert_service,
        )
    elif page == "How It Works":
        render_how_it_works_page(readiness_rows=readiness_rows)
    else:
        render_about_page(repo_root=_REPO_ROOT)


if __name__ == "__main__":
    main()

