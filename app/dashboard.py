"""Threat Situation Detection — Streamlit Human Review Dashboard entrypoint."""
from __future__ import annotations

import sys
from pathlib import Path

for _p in (Path(__file__).resolve().parents[1], Path(__file__).resolve().parents[1] / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import streamlit as st

from app.runner import build_available_pipeline
from app.ui_common import (
    detector_status_rows,
    get_app_config,
    get_sqlite_store,
)

st.set_page_config(
    page_title="Threat Situation Detection — Review Console",
    page_icon="🛡️",
    layout="wide",
)

st.title("Threat Situation Detection — Human Review Console")
st.info(
    "This pipeline flags potential violence, risk-pattern interactions, and crowd/stampede "
    "conditions for **human review** only. Automated scores never confirm intent or replace an operator."
)

cfg = get_app_config()
_, statuses = build_available_pipeline(cfg)
store = get_sqlite_store(cfg)
alerts = store.list_alerts()

col1, col2, col3, col4 = st.columns(4)
col1.metric("Active Detectors", sum(1 for s in statuses if s.active))
col2.metric("Total Logged Alerts", len(alerts))
col3.metric("Pending Review ('new')", sum(1 for a in alerts if a["status"] == "new"))
col4.metric("Confirmed Alerts", sum(1 for a in alerts if a["status"] == "confirmed"))

st.subheader("Registered Detector Availability")
st.dataframe(detector_status_rows(statuses), width="stretch", hide_index=True)

st.subheader("Console Pages")
st.markdown(
    """
- **1 Monitor**: Run the live pipeline step-by-step on UMN clips, UCF-Crime samples, normal footage, uploaded clips, or a consented webcam feed, and view scores, frame overlays, and alerts.
- **2 Alerts**: Filter logged alerts (`source`, `detector`, `status`, `date`), inspect scores, mark **Confirm** / **False alarm** / **Dismiss** with reviewer notes, and export to CSV.
- **3 Results**: Review evaluation reports (`docs/results/*.md`), plots, and blurred failure-case thumbnails.
- **4 Health**: Run `scripts/check_all.py` to inspect environment, data, model, and alert DB readiness.
"""
)

