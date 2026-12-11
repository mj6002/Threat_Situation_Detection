"""Page 7: Academic project profile, architecture context, limitations, and ethics."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from ui.components import render_disclaimer, render_page_header


def _read_declared_packages(repo_root: Path) -> list[str]:
    pkgs: list[str] = []
    for fname in ("requirements.txt", "requirements-dev.txt"):
        p = repo_root / fname
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            clean = line.strip()
            if clean and not clean.startswith("#") and clean not in pkgs:
                pkgs.append(clean)
    return pkgs


def render_about_page(*, repo_root: Path) -> None:
    """Render About Project page grounded strictly in repository facts."""
    render_page_header(
        "About Project",
        "Computer Vision Based Detection of Threat Situations for Public and Women's Safety — MBM University, Jodhpur.",
        status_label="Final-Year Minor Project",
        status_variant="blue",
        breadcrumb="Sentinel Vision / About Project",
    )
    render_disclaimer(
        "Sentinel Vision is an alerting decision-support system for human operators. It performs zero identity recognition and zero automated enforcement."
    )

    pkgs = _read_declared_packages(repo_root)

    left, right = st.columns([1.25, 1.0])
    with left:
        st.markdown(
            """
            <div class="sv-card">
                <h4 style="color:#F1F5F9;margin-top:0;">Problem Statement</h4>
                <p style="font-size:0.86rem;color:#CBD5E1;line-height:1.6;">
                    Public CCTV operators monitor too many feeds simultaneously, causing critical delays when responding to emerging violence, lone-person targeting/harassment-risk interactions, or sudden crowd stampedes. Simple motion-speed thresholds overwhelm reviewers with thousands of false alarms per hour.
                </p>
                <h4 style="color:#F1F5F9;">Project Objectives</h4>
                <ul style="font-size:0.85rem;color:#CBD5E1;line-height:1.65;">
                    <li>Modularize video safety monitoring around a clean shared detector contract (<code>Segment -> DetectorOutput</code>).</li>
                    <li>Detect stampede-prone crowd panics using optical-flow speed surges, radial divergence, directional disorder entropy, and motion energy while suppressing calm-motion false alarms.</li>
                    <li>Flag geometric risk-pattern interactions (rapid approach, surrounding, retreat-and-follow) strictly as review indicators without confirming harassment.</li>
                    <li>Persist alerts in SQLite (WAL mode) for structured human review, notes, and analytics.</li>
                </ul>
                <h4 style="color:#F1F5F9;">Proposed Solution & Technical Architecture</h4>
                <p style="font-size:0.86rem;color:#CBD5E1;line-height:1.6;">
                    Sentinel Vision streams sampled video windows through three decoupled detectors, fuses confident scores via configurable max/weighted-mean fusion, smooths transient spikes with temporal persistence (<code>min_consecutive=3</code>, <code>cooldown=30s</code>), and logs incidents to SQLite for operator verification.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right:
        st.markdown(
            f"""
            <div class="sv-card">
                <h4 style="color:#F1F5F9;margin-top:0;">Team & Academic Metadata</h4>
                <div style="font-size:0.85rem;color:#CBD5E1;line-height:1.75;">
                    <div><strong>Project Title:</strong> Computer Vision Based Detection of Threat Situations for Public and Women's Safety</div>
                    <div><strong>University:</strong> MBM University, Jodhpur</div>
                    <div><strong>Project Type:</strong> Final-Year Minor Project</div>
                    <div><strong>Team Members:</strong> Manan Jain (Role A — Detection, Tracking, Pose, Violence, Evaluation) &amp; Role B Partner (Crowd Detector, Risk-Pattern Rules, Alert Store, Sentinel Vision Dashboard, Fusion Tuning)</div>
                </div>
                <hr style="border-color:#24344D;margin:0.85rem 0;"/>
                <h4 style="color:#F1F5F9;margin-top:0;">Declared Technology Stack</h4>
                <div style="font-size:0.82rem;color:#94A3B8;line-height:1.6;">
                    Python · OpenCV · Streamlit · SQLite3 (WAL) · Plotly · {", ".join(pkgs)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="sv-card">
                <h4 style="color:#F1F5F9;margin-top:0;">Key Features</h4>
                <ul style="font-size:0.83rem;color:#CBD5E1;line-height:1.65;">
                    <li>Real-time &amp; offline segment processing connected to <code>ThreatPipeline</code></li>
                    <li>Honest module readiness checks (no fabricated stubs)</li>
                    <li>122x lower false alarms/hr on UMN than raw speed thresholding</li>
                    <li>Interactive SQLite triage with evidence frames and CSV export</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="sv-card">
                <h4 style="color:#F1F5F9;margin-top:0;">Known Limitations</h4>
                <ul style="font-size:0.83rem;color:#CBD5E1;line-height:1.65;">
                    <li>UMN benchmark is small &amp; staged (11 clips, 3 fixed scenes)</li>
                    <li>Farneback optical flow loses displacement at sparse 0.5s frame gaps</li>
                    <li>Normal/negative video footage still needed for full false-alarm benchmarking</li>
                    <li>Role A's tracking, pose, and violence modules remain in development</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="sv-card">
                <h4 style="color:#F1F5F9;margin-top:0;">Future Scope</h4>
                <ul style="font-size:0.83rem;color:#CBD5E1;line-height:1.65;">
                    <li>Integrate Role A's YOLOv8 + ByteTrack + Pose pipelines seamlessly</li>
                    <li>Complete Phase V Violence detector &amp; multi-detector Fusion Tuning</li>
                    <li>Evaluate on consented staged multi-person interaction clips (Phase 8)</li>
                    <li>Add RTSP camera ingestion once hardware validation completes</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

