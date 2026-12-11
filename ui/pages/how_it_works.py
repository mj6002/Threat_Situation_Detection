"""Page 6: Interactive visual pipeline explanation for academic viva review."""
from __future__ import annotations

from typing import Any

import streamlit as st

from ui.components import render_disclaimer, render_page_header, status_badge_html


def _render_architecture_diagram() -> None:
    st.markdown(
        """
        <div class="sv-card" style="padding:1.4rem;">
            <div style="font-size:0.9rem;font-weight:600;color:#22D3EE;text-transform:uppercase;letter-spacing:0.05em;margin-bottom:0.85rem;">
                End-to-End Computer Vision Architecture
            </div>
            <pre style="background:#0B1120;border:1px solid #24344D;border-radius:12px;padding:1.1rem;color:#E2E8F0;font-size:0.84rem;line-height:1.45;overflow-x:auto;text-align:center;">
INPUT VIDEO
    |
FRAME SAMPLING  (every 0.5s, 6 frames -> Segment)
    |
PERSON DETECTION  (YOLOv8 person boxes [Owner A stub])
    |
PERSON TRACKING  (ByteTrack IDs -> segment.tracks [Owner A stub])
    |
POSE + MOTION FEATURES  (keypoints -> segment.poses [Owner A stub])
    |
    +-------------------------------+-------------------------------+
    |                               |                               |
VIOLENCE DETECTOR         HARASSMENT-RISK MODULE           CROWD ANALYSIS
(Action Recognition)      (3 Track-Geometry Rules)         (Optical Flow + Energy)
    |                               |                               |
    +-------------------------------+-------------------------------+
                                    |
                          THREAT SCORE FUSION  (max / weighted_mean)
                                    |
                         TEMPORAL PERSISTENCE  (N hits + cooldown)
                                    |
                           ALERT GENERATION
                                    |
                        SQLITE / SENTINEL VISION UI
            </pre>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_how_it_works_page(*, readiness_rows: list[dict[str, Any]]) -> None:
    """Render educational viva-ready architecture explanation."""
    render_page_header(
        "How It Works",
        "Plain-language pipeline walkthrough, module contracts, and viva-ready computer vision concepts.",
        status_label="Architecture Reference",
        status_variant="blue",
        breadcrumb="Sentinel Vision / How It Works",
    )
    render_disclaimer("Every detector outputs risk likelihood and confidence for human review — never guilt or automatic enforcement.")

    _render_architecture_diagram()

    # Contract section
    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="sv-card">
                <h4 style="color:#F1F5F9;margin-top:0;">Shared Data Contract (<code>types.py</code>)</h4>
                <p style="font-size:0.86rem;color:#94A3B8;line-height:1.6;">
                    All three threat detectors share one clean interface so team members can build detectors independently without blocking one another:
                </p>
                <div style="background:#0B1120;border:1px solid #24344D;border-radius:10px;padding:0.85rem;font-family:monospace;font-size:0.82rem;color:#22D3EE;">
                    Segment(frames, timestamps, tracks=None, poses=None)<br/>
                    &nbsp;&nbsp;&nbsp;&nbsp;|<br/>
                    &nbsp;&nbsp;&nbsp;&nbsp;v<br/>
                    DetectorOutput(name, score in [0..1], confidence in [0..1], meta)
                </div>
                <p style="font-size:0.82rem;color:#94A3B8;margin-top:0.65rem;">
                    <strong>Why separate score and confidence?</strong> If a scene is completely static, dark, or missing tracks, a detector returns low confidence so Threat Score Fusion (<code>min_confidence = 0.3</code>) ignores uncertain signals instead of letting noise trigger false alarms.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with c2:
        st.markdown(
            """
            <div class="sv-card">
                <h4 style="color:#F1F5F9;margin-top:0;">Current Pipeline Readiness by Stage</h4>
            """,
            unsafe_allow_html=True,
        )
        for row in readiness_rows:
            st_str = row["status"]
            variant = "green" if st_str.startswith("Ready") else ("amber" if "In Dev" in st_str else "blue")
            st.markdown(
                f'<div style="display:flex;justify-content:space-between;align-items:center;'
                f'padding:0.32rem 0;border-bottom:1px solid #1E293B;font-size:0.82rem;">'
                f'<span><strong style="color:#F1F5F9;">{row["stage"]}</strong> '
                f'<span style="color:#64748B;">({row["module"]})</span></span>'
                f'{status_badge_html(st_str, variant)}</div>',
                unsafe_allow_html=True,
            )
        st.markdown("</div>", unsafe_allow_html=True)

    st.markdown("#### Core Computer Vision Concepts (Expandable Viva Guide)")
    faqs: tuple[tuple[str, str], ...] = (
        (
            "What is frame sampling?",
            "Instead of running heavy neural networks on all 30 frames per second, the pipeline samples frames every `0.5` seconds (`sampling.every_seconds`) and groups `6` consecutive samples (`2.5` s span) into a `Segment`. Evaluation slides that window every `0.5` s (`eval_hop_s`) so brief events such as 2–4 s crowd panics are not missed between fixed cuts.",
        ),
        (
            "What is person detection?",
            "A single-stage object detector (such as YOLOv8 filtered strictly to the `person` class) locates rectangular bounding boxes `[x1, y1, x2, y2, conf]` in each frame without recognising faces or identities. *(Status in repo: Role A stub pending implementation.)*",
        ),
        (
            "What is object tracking?",
            "Multi-object tracking (ByteTrack) links person detections across frames into persistent `track_id` trajectories `{track_id: [(t, x1, y1, x2, y2), ...]}`. Tracking at ~10 fps prevents ID switches so speed and direction features stay reliable. *(Status in repo: Role A stub pending implementation; cached track JSONs are already supported.)*",
        ),
        (
            "What is pose estimation?",
            "Pose estimation extracts 2D body keypoints (shoulders, wrists, hips, ankles) per tracked individual so models can measure posture shifts, defensive stances, or rapid arm strikes. *(Status in repo: Role A stub pending implementation.)*",
        ),
        (
            "What is optical flow?",
            "Dense Farneback optical flow estimates the pixel-wise 2D velocity field `(u, v)` between consecutive frames without needing bounding boxes. From `(u, v)`, CrowdDetector extracts `speed` (px/s), `speed_rise` (z-score above a calm rolling baseline), `divergence` (`du/dx + dv/dy`, capturing outward scattering during stampedes), `direction_entropy` (disorder across 12 angle bins), plus temporal `motion_energy` and `motion_energy_rise`.",
        ),
        (
            "What is action recognition?",
            "Spatiotemporal action recognition classifies sequences of frames or skeletons over time (such as kicking, hitting, pushing, or physical struggles) into a violence likelihood score in `[0, 1]`. *(Status in repo: Role A stub awaiting training data and normal baseline footage.)*",
        ),
        (
            "What is score fusion?",
            "Fusion (`src/threat_detection/fusion/threat_score.py`) filters out outputs below `min_confidence` (`0.3`), applies per-detector weights (`violence: 1.0`, `crowd: 1.0`, `harassment_risk: 0.8`), and combines them using either `max` mode (one high-confidence detector can raise an alert without dilution) or `weighted_mean` (for ablation comparison).",
        ),
        (
            "What is temporal persistence?",
            "`PersistenceAlerter` (`src/threat_detection/alerts/temporal.py`) prevents single-frame glitches from paging an operator: fused risk must stay `>= threshold` (`0.6`) for `min_consecutive` (`3`) segments in a row before logging an alert, followed by a `cooldown_seconds` (`30` s) suppression window.",
        ),
    )

    col_a, col_b = st.columns(2)
    for idx, (question, answer) in enumerate(faqs):
        target_col = col_a if idx % 2 == 0 else col_b
        with target_col, st.expander(question):
            st.markdown(answer)

