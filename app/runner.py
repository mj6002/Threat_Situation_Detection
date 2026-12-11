"""Dynamic detector discovery and pipeline runner (without editing shared pipeline.py)."""
from __future__ import annotations

import copy
import inspect
import json
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import yaml

from app.alert_store import AlertStore, detector_display_label
from threat_detection.alerts.temporal import PersistenceAlerter
from threat_detection.detectors.crowd import CrowdDetector
from threat_detection.detectors.crowd_eval_utils import iter_sliding_segments
from threat_detection.detectors.harassment import RiskPatternDetector
from threat_detection.detectors.violence import ViolenceDetector
from threat_detection.pipeline import PipelineResult, ThreatPipeline
from threat_detection.tracking.tracker import track_people
from threat_detection.types import Detector, Segment

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "default.yaml"


@dataclass(frozen=True)
class DetectorStatus:
    """Discovery status for one detector in ``build_available_pipeline``."""

    name: str
    label: str
    active: bool
    reason: str


def load_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the full YAML configuration dictionary."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        return dict(yaml.safe_load(fh) or {})


def apply_crowd_override_dict(
    config: Mapping[str, Any],
    override_path: str | Path,
) -> dict[str, Any]:
    """Return a copy of ``config`` with crowd parameters/model overridden in memory."""
    cfg = copy.deepcopy(dict(config))
    crowd_cfg = dict(cfg.get("crowd", {}))
    with Path(override_path).open("r", encoding="utf-8") as fh:
        ov = yaml.safe_load(fh) or {}
    if "crowd_model" in ov and isinstance(ov["crowd_model"], dict):
        crowd_cfg["model"] = ov["crowd_model"]
    else:
        section = ov.get("suggested_crowd", ov.get("crowd", ov))
        if isinstance(section, dict):
            crowd_cfg.update(section)
    cfg["crowd"] = crowd_cfg
    return cfg


def is_tracker_ready() -> tuple[bool, str]:
    """Return whether Owner A's tracking pipeline is implemented beyond its stub."""
    try:
        src = inspect.getsource(track_people)
    except OSError:
        return False, "tracker source unavailable"
    if "NotImplementedError" in src:
        return False, "tracker not implemented (stub)"
    return True, "tracker implemented"


def _has_cached_tracks(tracks_dir: Path) -> bool:
    return tracks_dir.exists() and any(tracks_dir.glob("*.json"))


def build_available_pipeline(
    config: Mapping[str, Any] | None = None,
    *,
    tracks_dir: str | Path | None = None,
    violence_model_path: str | Path | None = None,
) -> tuple[ThreatPipeline, list[DetectorStatus]]:
    """Discover ready detectors and construct ``ThreatPipeline`` without modifying ``pipeline.py``."""
    cfg = dict(config) if config is not None else load_config()
    app_cfg = cfg.get("app", {})
    sampling_cfg = cfg["sampling"]
    _ = sampling_cfg  # validated presence
    fusion_cfg = cfg["fusion"]
    alerts_cfg = cfg["alerts"]

    resolved_tracks_dir = Path(
        tracks_dir if tracks_dir is not None else app_cfg.get("tracks_dir", "data/processed/tracks")
    )
    resolved_violence_model = Path(
        violence_model_path
        if violence_model_path is not None
        else app_cfg.get("violence_model_path", "models/violence_lr.joblib")
    )

    detectors: list[Detector] = []
    statuses: list[DetectorStatus] = []

    # 1. Crowd / stampede detector (always available)
    crowd_det = CrowdDetector(cfg.get("crowd"))
    crowd_det.reset()
    detectors.append(crowd_det)
    statuses.append(
        DetectorStatus(
            name="crowd",
            label=detector_display_label("crowd"),
            active=True,
            reason="Optical flow + motion energy ready",
        )
    )

    # 2. Risk-pattern detector (needs live tracker or cached track JSONs)
    tracker_ok, tracker_reason = is_tracker_ready()
    cached_tracks_ok = _has_cached_tracks(resolved_tracks_dir)
    if tracker_ok or cached_tracks_ok:
        risk_det = RiskPatternDetector(cfg.get("harassment_risk"))
        detectors.append(risk_det)
        reason = (
            "Live tracker ready"
            if tracker_ok
            else f"Cached track JSON files found in {resolved_tracks_dir.as_posix()}"
        )
        statuses.append(
            DetectorStatus(
                name="harassment_risk",
                label=detector_display_label("harassment_risk"),
                active=True,
                reason=reason,
            )
        )
    else:
        statuses.append(
            DetectorStatus(
                name="harassment_risk",
                label=detector_display_label("harassment_risk"),
                active=False,
                reason=f"{tracker_reason} and no track JSONs in {resolved_tracks_dir.as_posix()}",
            )
        )

    # 3. Violence detector (needs trained model artefact)
    if resolved_violence_model.exists():
        detectors.append(ViolenceDetector())
        statuses.append(
            DetectorStatus(
                name="violence",
                label=detector_display_label("violence"),
                active=True,
                reason=f"Model found at {resolved_violence_model.as_posix()}",
            )
        )
    else:
        statuses.append(
            DetectorStatus(
                name="violence",
                label=detector_display_label("violence"),
                active=False,
                reason=f"Model missing ({resolved_violence_model.as_posix()})",
            )
        )

    alerter = PersistenceAlerter(
        threshold=float(alerts_cfg["threshold"]),
        min_consecutive=int(alerts_cfg["min_consecutive"]),
        cooldown_seconds=float(alerts_cfg["cooldown_seconds"]),
    )
    pipeline = ThreatPipeline(
        detectors=detectors,
        alerter=alerter,
        weights=dict(fusion_cfg["weights"]),
        min_confidence=float(fusion_cfg["min_confidence"]),
        fusion_mode=str(fusion_cfg["mode"]),
    )
    return pipeline, statuses


def reset_pipeline(pipeline: ThreatPipeline) -> None:
    """Reset any stateful detectors and temporal persistence on a pipeline."""
    for det in pipeline.detectors:
        reset_fn = getattr(det, "reset", None)
        if callable(reset_fn):
            reset_fn()
    pipeline.alerter._streak = 0
    pipeline.alerter._last_alert = None


def load_tracks_for_source(
    source_path: str | Path,
    tracks_dir: str | Path = Path("data/processed/tracks"),
) -> dict[Any, list[tuple[float, float, float, float, float]]] | None:
    """Load cached track JSON matching ``Path(source_path).stem`` if available."""
    stem = Path(source_path).stem
    candidate = Path(tracks_dir) / f"{stem}.json"
    if not candidate.exists():
        return None
    raw = json.loads(candidate.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and isinstance(raw.get("tracks"), dict):
        raw = raw["tracks"]
    if not isinstance(raw, dict):
        return None
    parsed: dict[Any, list[tuple[float, float, float, float, float]]] = {}
    for tid, pts in raw.items():
        if isinstance(pts, list):
            parsed[tid] = [
                tuple(float(v) for v in pt[:5])
                for pt in pts
                if isinstance(pt, (list, tuple)) and len(pt) >= 5
            ]
    return parsed or None


def attach_tracks_to_segment(
    segment: Segment,
    tracks: Mapping[Any, list[tuple[float, float, float, float, float]]] | None,
) -> Segment:
    """Attach clipped tracks for ``[segment.start, segment.end]`` onto ``segment``."""
    if not tracks or not segment.timestamps:
        return segment
    t0 = segment.start - 1e-6
    t1 = segment.end + 1e-6
    clipped: dict[Any, list[tuple[float, float, float, float, float]]] = {}
    for tid, pts in tracks.items():
        sub = [p for p in pts if t0 <= p[0] <= t1]
        if sub:
            clipped[tid] = sub
    segment.tracks = clipped or None
    return segment


def iter_source_segments(
    video_path: str | Path,
    config: Mapping[str, Any],
    *,
    hop_seconds: float | None = None,
    cached_tracks: Mapping[Any, list[tuple[float, float, float, float, float]]] | None = None,
) -> Iterator[Segment]:
    """Yield sliding ``Segment`` objects matching pipeline config via ``crowd_eval_utils``."""
    sampling_cfg = config["sampling"]
    crowd_cfg = config.get("crowd", {})
    hop = float(hop_seconds) if hop_seconds is not None else float(crowd_cfg.get("eval_hop_s", 0.5))
    for seg in iter_sliding_segments(
        str(video_path),
        every_seconds=float(sampling_cfg["every_seconds"]),
        frames_per_segment=int(sampling_cfg["frames_per_segment"]),
        hop_seconds=hop,
    ):
        yield attach_tracks_to_segment(seg, cached_tracks)


def iter_webcam_segments(
    camera_index: int,
    config: Mapping[str, Any],
    *,
    max_segments: int | None = None,
) -> Iterator[Segment]:
    """Capture live webcam frames into ``Segment`` objects using sampling config."""
    sampling_cfg = config["sampling"]
    every_s = float(sampling_cfg["every_seconds"])
    frames_per_seg = int(sampling_cfg["frames_per_segment"])
    cap = cv2.VideoCapture(int(camera_index))
    if not cap.isOpened():
        raise OSError(f"Cannot open webcam index {camera_index}")

    try:
        import time

        frames: list[Any] = []
        stamps: list[float] = []
        t0 = time.monotonic()
        emitted = 0
        while max_segments is None or emitted < max_segments:
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            now = time.monotonic() - t0
            if not stamps or (now - stamps[-1]) >= every_s:
                frames.append(frame)
                stamps.append(round(now, 3))
                if len(frames) == frames_per_seg:
                    yield Segment(frames=list(frames), timestamps=list(stamps))
                    emitted += 1
                    frames.pop(0)
                    stamps.pop(0)
            time.sleep(0.02)
    finally:
        cap.release()


def log_alert_if_triggered(
    store: AlertStore,
    source: str,
    segment: Segment,
    result: PipelineResult,
) -> int | None:
    """Persist an alert to ``store`` using ``result.fused.top_detector`` (or max score)."""
    if not result.alert or not result.outputs:
        return None
    top_name = result.fused.top_detector
    best_out = next((o for o in result.outputs if o.name == top_name), None)
    if best_out is None:
        best_out = max(result.outputs, key=lambda o: o.score * o.confidence)
    return store.add_alert(
        source=source,
        segment_start=segment.start,
        segment_end=segment.end,
        detector=best_out.name,
        score=best_out.score,
        confidence=best_out.confidence,
        fused_score=result.fused.score,
        status="new",
        reviewer_note="",
    )

