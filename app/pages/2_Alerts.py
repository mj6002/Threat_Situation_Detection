"""Page 2: Filter, inspect, review, and export logged alerts."""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path
from typing import Any

for _p in (Path(__file__).resolve().parents[2], Path(__file__).resolve().parents[2] / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd
import streamlit as st
from app.alert_store import VALID_STATUSES, detector_display_label
from app.ui_common import REPO_ROOT, get_app_config, get_sqlite_store

st.set_page_config(page_title="Alerts — Threat Detection", layout="wide")
st.title("2. Alert Review Queue")
st.caption("Human-in-the-loop triage backed by outputs/alerts.db (SQLite WAL).")

cfg = get_app_config()
store = get_sqlite_store(cfg)
all_alerts = store.list_alerts()

with st.sidebar:
    st.header("Alert Filters")
    sources = ["All", *sorted({a["source"] for a in all_alerts})]
    detectors_raw = sorted({a["detector"] for a in all_alerts})
    det_options = ["All", *detectors_raw]

    f_source = st.selectbox("Source", options=sources)
    f_detector = st.selectbox(
        "Detector",
        options=det_options,
        format_func=lambda x: "All" if x == "All" else detector_display_label(x),
    )
    f_status = st.multiselect("Status", options=list(VALID_STATUSES), default=[])

    use_dates = st.checkbox("Filter by UTC date range", value=False)
    date_from: str | None = None
    date_to: str | None = None
    if use_dates:
        d_start = st.date_input("From", value=date(2026, 1, 1))
        d_end = st.date_input("To", value=date.today())
        date_from = d_start.isoformat()
        date_to = d_end.isoformat()

filters: dict[str, Any] = {}
if f_source != "All":
    filters["source"] = f_source
if f_detector != "All":
    filters["detector"] = f_detector
if f_status:
    filters["status"] = f_status
if date_from:
    filters["date_from"] = date_from
if date_to:
    filters["date_to"] = date_to

filtered = store.list_alerts(filters)

k1, k2, k3, k4 = st.columns(4)
k1.metric("Matching Alerts", len(filtered))
k2.metric("New", sum(1 for a in filtered if a["status"] == "new"))
k3.metric("Confirmed", sum(1 for a in filtered if a["status"] == "confirmed"))
k4.metric("False alarm / Dismissed", sum(1 for a in filtered if a["status"] in {"false_alarm", "dismissed"}))

if filtered:
    display_rows = []
    for row in filtered:
        item = dict(row)
        item["detector"] = detector_display_label(item["detector"])
        display_rows.append(item)
    df = pd.DataFrame(display_rows)
    st.dataframe(df, width="stretch", hide_index=True)

    csv_bytes = df.to_csv(index=False).encode("utf-8")
    col_exp1, col_exp2 = st.columns([1, 2])
    col_exp1.download_button(
        "Download filtered CSV",
        data=csv_bytes,
        file_name="alerts_export.csv",
        mime="text/csv",
    )
    if col_exp2.button("Save CSV to outputs/alerts_export.csv"):
        out_path = store.export_csv(REPO_ROOT / "outputs" / "alerts_export.csv", filters)
        st.success(f"Exported {len(filtered)} alerts to {out_path.as_posix()}")

    st.divider()
    st.subheader("Review Individual Alerts")
    for alert in filtered:
        aid = int(alert["id"])
        det_label = detector_display_label(alert["detector"])
        header = (
            f"#{aid} | {alert['status'].upper()} | {det_label} | "
            f"fused={alert['fused_score']:.3f} | {alert['segment_start']:.2f}-{alert['segment_end']:.2f}s | {alert['source']}"
        )
        with st.expander(header, expanded=(alert["status"] == "new")):
            note = st.text_input(
                "Reviewer note",
                value=alert.get("reviewer_note", ""),
                key=f"note_{aid}",
            )
            c1, c2, c3 = st.columns(3)
            if c1.button("Confirm", key=f"confirm_{aid}", type="primary"):
                store.update_status(aid, "confirmed", note)
                st.rerun()
            if c2.button("False alarm", key=f"fa_{aid}"):
                store.update_status(aid, "false_alarm", note)
                st.rerun()
            if c3.button("Dismiss", key=f"dismiss_{aid}"):
                store.update_status(aid, "dismissed", note)
                st.rerun()
else:
    st.info("No alerts match the current filters. Run the Monitor page or scripts/run_demo_video.py first.")

