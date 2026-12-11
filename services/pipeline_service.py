"""Pipeline orchestration service integrating Sentinel Vision with src/threat_detection."""
from __future__ import annotations

import inspect
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from app.alert_store import detector_display_label
from app.runner import (
    DetectorStatus,
    apply_crowd_override_dict,
    attach_tracks_to_segment,
    build_available_pipeline,
    iter_source_segments,
    load_config,
    load_tracks_for_source,
    reset_pipeline,
)

from services.video_service import VideoMetadata
from threat_detection.detection.person_detector import PersonDetector
from threat_detection.detectors.harassment import RiskPatternDetector
from threat_detection.detectors.violence import ViolenceDetector
from threat_detection.features.pose_motion import extract_pose_motion
from threat_detection.pipeline import ThreatPipeline
from threat_detection.tracking.tracker import track_people
from threat_detection.types import DetectorOutput, Segment


def _func_is_stub(fn: Any) -> bool:
    try:
        src = inspect.getsource(fn)
    except OSError:
        return True
    return "NotImplementedError" in src


def get_pipeline_readiness(
    config: Mapping[str, Any],
    repo_root: Path,
) -> list[dict[str, Any]]:
    """Return honest stage-by-stage implementation status across the entire repository."""
    app_cfg = config.get("app", {})
    tracks_dir = repo_root / Path(app_cfg.get("tracks_dir", "data/processed/tracks"))
    violence_model = repo_root / Path(app_cfg.get("violence_model_path", "models/violence_lr.joblib"))

    person_stub = _func_is_stub(PersonDetector.detect)
    track_stub = _func_is_stub(track_people)
    pose_stub = _func_is_stub(extract_pose_motion)
    violence_stub = _func_is_stub(ViolenceDetector.predict)
    cached_tracks = list(tracks_dir.glob("*.json")) if tracks_dir.exists() else []

    return [
        {
            "stage": "Frame Sampling",
            "module": "io/video.py + crowd_eval_utils.py",
            "status": "Ready",
            "detail": (
                f"every {config['sampling']['every_seconds']}s, "
                f"{config['sampling']['frames_per_segment']} frames/segment, "
                f"hop {config.get('crowd', {}).get('eval_hop_s', 0.5)}s"
            ),
        },
        {
            "stage": "Person Detection",
            "module": "detection/person_detector.py",
            "status": "In Development" if person_stub else "Ready",
            "detail": "Owner A stub (YOLOv8 pending)" if person_stub else "YOLOv8 person detector ready",
        },
        {
            "stage": "Object Tracking",
            "module": "tracking/tracker.py",
            "status": "Cached Only" if (track_stub and cached_tracks) else ("In Development" if track_stub else "Ready"),
            "detail": (
                f"{len(cached_tracks)} cached JSON file(s)"
                if cached_tracks
                else ("Owner A stub (ByteTrack pending)" if track_stub else "ByteTrack active")
            ),
        },
        {
            "stage": "Pose & Motion",
            "module": "features/pose_motion.py",
            "status": "In Development" if pose_stub else "Ready",
            "detail": "Owner A stub (pose extraction pending)" if pose_stub else "Pose extraction ready",
        },
        {
            "stage": "Violence / Abuse",
            "module": "detectors/violence.py",
            "status": "In Development" if (violence_stub or not violence_model.exists()) else "Ready",
            "detail": (
                "Owner A stub & trained model pending"
                if violence_stub or not violence_model.exists()
                else f"Model loaded: {violence_model.name}"
            ),
        },
        {
            "stage": "Risk-pattern",
            "module": "detectors/harassment.py",
            "status": "Ready (Rule Engine)" if (not track_stub or cached_tracks) else "Awaiting Tracks",
            "detail": (
                "3 rules implemented (approach, surrounding, follow); waiting on video tracks"
                if (track_stub and not cached_tracks)
                else "Active on tracks"
            ),
        },
        {
            "stage": "Crowd / Stampede",
            "module": "detectors/crowd.py",
            "status": "Ready",
            "detail": "Farneback flow + divergence + entropy + motion energy active",
        },
        {
            "stage": "Fusion & Alerts",
            "module": "fusion/threat_score.py + alerts/temporal.py",
            "status": "Ready",
            "detail": (
                f"mode={config['fusion']['mode']}, "
                f"threshold={config['alerts']['threshold']}, "
                f"min_consecutive={config['alerts']['min_consecutive']}"
            ),
        },
    ]


def estimate_segment_count(meta: VideoMetadata, config: Mapping[str, Any], hop_seconds: float) -> int:
    """Estimate number of sliding segments from video duration and sampling config."""
    if not meta.readable or meta.duration_s <= 0.0:
        return 1
    every_s = float(config["sampling"]["every_seconds"])
    frames_per_seg = int(config["sampling"]["frames_per_segment"])
    win_span = max(0.0, (frames_per_seg - 1) * every_s)
    if meta.duration_s < win_span:
        return 1
    step = hop_seconds if hop_seconds > 0.0 else frames_per_seg * every_s
    return max(1, math.floor((meta.duration_s - win_span) / max(step, 0.1)) + 1)


def describe_detector_output(output: DetectorOutput) -> str:
    """Build a concise human-readable explanation directly from ``DetectorOutput.meta``."""
    meta = output.meta or {}
    label = detector_display_label(output.name)
    if meta.get("reason") and output.confidence == 0.0:
        return f"{label}: inactive/degraded ({meta['reason']})"

    if output.name == "crowd":
        warm = "warmed up" if meta.get("warmed_up") else "warming up"
        return (
            f"Crowd ({warm}): speed={meta.get('speed', 0.0):.1f} px/s, "
            f"z-rise={meta.get('speed_rise', 0.0):.2f}, "
            f"div={meta.get('divergence', 0.0):.2f}, "
            f"entropy={meta.get('direction_entropy', 0.0):.2f}, "
            f"energy={meta.get('motion_energy', 0.0):.1f}"
        )

    if output.name == "harassment_risk":
        fired = meta.get("rules_fired") or []
        ids = meta.get("involved_ids") or []
        if fired:
            return f"Risk-pattern rules triggered: {', '.join(fired)} (IDs: {ids})"
        return "Risk-pattern: no elevated interaction rules triggered"

    return f"{label}: score={output.score:.3f}, confidence={output.confidence:.3f}"


def run_synthetic_risk_check(scenario_key: str, config: Mapping[str, Any]) -> DetectorOutput:
    """Evaluate ``RiskPatternDetector`` on a deterministic synthetic track scenario."""
    from tests.fixtures.make_tracks import all_scenarios

    scenarios = {s["key"]: s for s in all_scenarios()}
    chosen = scenarios[scenario_key]
    detector = RiskPatternDetector(config.get("harassment_risk"))
    seg = Segment(frames=[], timestamps=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], tracks=chosen["tracks"])
    return detector.predict(seg)


def create_runtime_pipeline(
    repo_root: Path,
    *,
    use_calibrated_v2: bool = False,
) -> tuple[dict[str, Any], ThreatPipeline, list[DetectorStatus]]:
    """Load config, apply optional calibrated crowd v2 override, and build ``ThreatPipeline``."""
    cfg = load_config(repo_root / "configs" / "default.yaml")
    v2_path = repo_root / "outputs" / "results" / "crowd_v2_model.yaml"
    if use_calibrated_v2 and v2_path.exists():
        cfg = apply_crowd_override_dict(cfg, v2_path)
    pipeline, statuses = build_available_pipeline(
        cfg,
        tracks_dir=repo_root / Path(cfg.get("app", {}).get("tracks_dir", "data/processed/tracks")),
        violence_model_path=repo_root / Path(cfg.get("app", {}).get("violence_model_path", "models/violence_lr.joblib")),
    )
    return cfg, pipeline, statuses


__all__ = [
    "attach_tracks_to_segment",
    "create_runtime_pipeline",
    "describe_detector_output",
    "estimate_segment_count",
    "get_pipeline_readiness",
    "iter_source_segments",
    "load_tracks_for_source",
    "reset_pipeline",
    "run_synthetic_risk_check",
]

