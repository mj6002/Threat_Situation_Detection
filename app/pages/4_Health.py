"""Page 4: System health diagnostics executing scripts/check_all.py."""
from __future__ import annotations

import sys
from pathlib import Path

for _p in (Path(__file__).resolve().parents[2], Path(__file__).resolve().parents[2] / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import pandas as pd
import streamlit as st
from scripts.check_all import run_all_checks

st.set_page_config(page_title="Health — Threat Detection", layout="wide")
st.title("4. System Health Check")
st.caption("Checks Python environment, imports, config sections, datasets, models, and alert store.")

if "health_rows" not in st.session_state:
    st.session_state["health_rows"] = run_all_checks()

if st.button("Run Health Check", type="primary"):
    st.session_state["health_rows"] = run_all_checks()

rows = st.session_state["health_rows"]
pass_n = sum(1 for r in rows if r["status"] == "PASS")
warn_n = sum(1 for r in rows if r["status"] == "WARN")
fail_n = sum(1 for r in rows if r["status"] == "FAIL")

c1, c2, c3 = st.columns(3)
c1.metric("PASS", pass_n)
c2.metric("WARN", warn_n)
c3.metric("FAIL", fail_n)

df = pd.DataFrame(rows)
st.dataframe(df, width="stretch", hide_index=True)

if fail_n > 0:
    st.error("One or more critical checks failed. See the Hint column above to resolve.")
elif warn_n > 0:
    st.warning("Core system ready; optional components or Owner A artefacts show WARN.")
else:
    st.success("All checks passed cleanly.")

