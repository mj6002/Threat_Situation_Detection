"""Page 3: Evaluation summaries, result plots, and privacy-blurred failure thumbnails."""
from __future__ import annotations

import json
import sys
from pathlib import Path

for _p in (Path(__file__).resolve().parents[2], Path(__file__).resolve().parents[2] / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import streamlit as st
from app.ui_common import REPO_ROOT, blur_image_for_privacy

st.set_page_config(page_title="Results — Threat Detection", layout="wide")
st.title("3. Evaluation Results & Failure Cases")
st.caption("Displays markdown reports from docs/results/, plots from outputs/results/, and blurred failure thumbnails.")

docs_dir = REPO_ROOT / "docs" / "results"
md_files = sorted(docs_dir.glob("*.md")) if docs_dir.exists() else []

if md_files:
    tabs = st.tabs([p.name for p in md_files])
    for tab, md_path in zip(tabs, md_files, strict=True):
        with tab:
            st.markdown(md_path.read_text(encoding="utf-8"))
else:
    st.info("No markdown evaluation reports found under docs/results/.")

st.divider()
st.subheader("Result Plots")
results_plots = sorted((REPO_ROOT / "outputs" / "results").glob("*.png")) if (REPO_ROOT / "outputs" / "results").exists() else []
demo_plots = sorted((REPO_ROOT / "outputs" / "demo").glob("*_plot.png")) if (REPO_ROOT / "outputs" / "demo").exists() else []
all_plots = results_plots + demo_plots

if all_plots:
    cols = st.columns(2)
    for idx, plot_path in enumerate(all_plots):
        cols[idx % 2].image(str(plot_path), caption=plot_path.relative_to(REPO_ROOT).as_posix(), width="stretch")
else:
    st.info("No PNG plots found under outputs/results/ or outputs/demo/ yet.")

st.divider()
st.subheader("Failure Case Thumbnails (Privacy Blurred)")
st.caption("All failure images from outputs/failures/ are blurred with Gaussian smoothing before display.")
fail_root = REPO_ROOT / "outputs" / "failures"
fail_imgs = sorted(fail_root.rglob("*.png")) if fail_root.exists() else []

if fail_imgs:
    cols = st.columns(2)
    for idx, img_path in enumerate(fail_imgs):
        blurred = blur_image_for_privacy(img_path)
        if blurred is None:
            continue
        sidecar = img_path.with_suffix(".json")
        caption = img_path.name
        if sidecar.exists():
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
                caption = (
                    f"{img_path.name} | score={meta.get('score', '?')} | "
                    f"conf={meta.get('confidence', '?')} | kind={meta.get('kind', '')}"
                )
            except ValueError:
                pass
        cols[idx % 2].image(blurred, caption=f"[BLURRED] {caption}", width="stretch")
else:
    st.info("No failure images found under outputs/failures/.")

