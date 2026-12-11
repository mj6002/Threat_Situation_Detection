"""Risk-pattern detector operating on multi-person bounding-box tracks.

This module evaluates geometric and motion interaction risk patterns
(rapid approach, surrounding geometry, retreat-and-follow). It flags patterns
for human review and never claims confirmed harassment.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from threat_detection.types import Detector, DetectorOutput, Segment

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "default.yaml"

UI_LABEL = "Risk-pattern"


def _clip01(val: float) -> float:
    if not math.isfinite(val):
        return 0.0
    return max(0.0, min(1.0, float(val)))


def _ramp(val: float, low: float, high: float) -> float:
    if not math.isfinite(val):
        return 0.0
    if high <= low:
        return 1.0 if val >= high else 0.0
    return _clip01((val - low) / (high - low))


def _inv_ramp(val: float, close_val: float, far_val: float) -> float:
    if not math.isfinite(val):
        return 0.0
    if far_val <= close_val:
        return 1.0 if val <= close_val else 0.0
    return _clip01((far_val - val) / (far_val - close_val))


def load_risk_pattern_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the ``harassment_risk`` configuration section from a YAML file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if "harassment_risk" not in data or not isinstance(data["harassment_risk"], dict):
        raise KeyError(f"Missing 'harassment_risk' section in config: {path}")
    return dict(data["harassment_risk"])


def noisy_or_combine(weighted_rules: Sequence[tuple[float, float]]) -> float:
    """Combine rule scores in ``[0, 1]`` using ``1 - prod(1 - w_i * r_i)``."""
    survival = 1.0
    for weight, score in weighted_rules:
        w = _clip01(float(weight))
        r = _clip01(float(score))
        survival *= 1.0 - w * r
    return _clip01(1.0 - survival)


def _extract_tracks(raw_tracks: Any, anchor: str = "center") -> list[tuple[Any, np.ndarray]]:
    """Convert raw contract tracks into sorted ``[(track_id, array[t, x, y, h]), ...]``."""
    if not isinstance(raw_tracks, Mapping):
        return []

    parsed: list[tuple[Any, np.ndarray]] = []
    for track_id, points in raw_tracks.items():
        if not isinstance(points, Sequence) or isinstance(points, (str, bytes)):
            continue
        valid_rows: list[tuple[float, float, float, float]] = []
        for pt in points:
            if not isinstance(pt, Sequence) or isinstance(pt, (str, bytes)) or len(pt) < 5:
                continue
            try:
                t = float(pt[0])
                x1 = float(pt[1])
                y1 = float(pt[2])
                x2 = float(pt[3])
                y2 = float(pt[4])
            except (TypeError, ValueError):
                continue
            if not all(math.isfinite(v) for v in (t, x1, y1, x2, y2)):
                continue
            if x2 <= x1 or y2 <= y1:
                continue
            h = max(y2 - y1, 1e-6)
            cx = 0.5 * (x1 + x2)
            cy = y2 if anchor == "bottom_center" else 0.5 * (y1 + y2)
            valid_rows.append((t, cx, cy, h))

        if not valid_rows:
            continue
        valid_rows.sort(key=lambda row: row[0])
        deduped: list[tuple[float, float, float, float]] = []
        for row in valid_rows:
            if deduped and abs(row[0] - deduped[-1][0]) <= 1e-6:
                deduped[-1] = row
            else:
                deduped.append(row)
        parsed.append((track_id, np.asarray(deduped, dtype=np.float64)))

    parsed.sort(key=lambda item: str(item[0]))
    return parsed


def smooth_trajectory(pts: np.ndarray, window: int) -> np.ndarray:
    """Apply edge-preserving moving average smoothing to ``x, y, h`` columns."""
    if pts.size == 0 or window <= 1 or len(pts) < 2:
        return pts.copy()

    w = max(1, int(window))
    half = w // 2
    out = pts.copy()
    n = len(pts)
    for idx in range(n):
        lo = max(0, idx - half)
        hi = min(n, idx + half + 1)
        out[idx, 1:] = np.mean(pts[lo:hi, 1:], axis=0)
    return out


def match_pair_timestamps(
    a: np.ndarray,
    b: np.ndarray,
    tol_s: float = 0.08,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Align track ``b`` onto track ``a`` timestamps within ``tol_s``."""
    if len(a) == 0 or len(b) == 0:
        empty = np.empty((0, 4), dtype=np.float64)
        return np.empty((0,), dtype=np.float64), empty, empty

    b_times = b[:, 0]
    matched_t: list[float] = []
    matched_a: list[np.ndarray] = []
    matched_b: list[np.ndarray] = []

    for row in a:
        t = float(row[0])
        pos = int(np.searchsorted(b_times, t))
        candidates: list[int] = []
        if pos < len(b_times):
            candidates.append(pos)
        if pos > 0:
            candidates.append(pos - 1)
        best_idx = min(candidates, key=lambda idx: abs(float(b_times[idx]) - t))
        if abs(float(b_times[best_idx]) - t) <= tol_s:
            matched_t.append(t)
            matched_a.append(row)
            matched_b.append(b[best_idx])

    if not matched_t:
        empty = np.empty((0, 4), dtype=np.float64)
        return np.empty((0,), dtype=np.float64), empty, empty

    return (
        np.asarray(matched_t, dtype=np.float64),
        np.asarray(matched_a, dtype=np.float64),
        np.asarray(matched_b, dtype=np.float64),
    )


def score_rapid_approach(a: np.ndarray, b: np.ndarray, cfg: Mapping[str, Any]) -> float:
    """Evaluate Rule 1 (rapid approach) for one aligned or unaligned track pair."""
    tol_s = float(cfg.get("match_tol_s", 0.08))
    min_pts = max(2, int(cfg.get("min_track_points", 3)))
    t, ma, mb = match_pair_timestamps(a, b, tol_s=tol_s)
    if len(t) < min_pts:
        return 0.0

    dt = np.diff(t)
    valid = dt > 1e-6
    if not np.any(valid):
        return 0.0

    heights = np.maximum(0.5 * (ma[:, 3] + mb[:, 3]), 1e-6)
    dist_px = np.hypot(ma[:, 1] - mb[:, 1], ma[:, 2] - mb[:, 2])
    d_norm = dist_px / heights

    rates = -np.diff(d_norm)[valid] / dt[valid]
    if rates.size == 0:
        return 0.0

    win = min(len(rates), max(1, int(cfg.get("approach_window_steps", 5))))
    kernel = np.ones(win, dtype=np.float64) / float(win)
    rolling_rates = np.convolve(rates, kernel, mode="valid")
    peak_closing = float(np.max(rolling_rates))

    tail_n = min(3, len(d_norm))
    final_dist_h = float(np.mean(d_norm[-tail_n:]))

    speed_factor = _ramp(
        peak_closing,
        float(cfg.get("approach_min_closing_speed", 0.35)),
        float(cfg.get("approach_high_closing_speed", 0.90)),
    )
    prox_factor = _inv_ramp(
        final_dist_h,
        float(cfg.get("approach_close_dist_h", 0.55)),
        float(cfg.get("approach_max_final_dist_h", 1.35)),
    )
    return _clip01(speed_factor * prox_factor)


def angular_coverage_deg(bearings_deg: Sequence[float]) -> float:
    """Return angular span (360 minus largest gap) in ``[0, 360]`` for bearings in degrees."""
    if len(bearings_deg) < 2:
        return 0.0
    ang = sorted(float(a) % 360.0 for a in bearings_deg)
    gaps = [ang[i + 1] - ang[i] for i in range(len(ang) - 1)]
    gaps.append((ang[0] + 360.0) - ang[-1])
    return max(0.0, min(360.0, 360.0 - max(gaps)))


def score_surrounding(
    center_idx: int,
    tracks: Sequence[tuple[Any, np.ndarray]],
    cfg: Mapping[str, Any],
) -> tuple[float, list[Any]]:
    """Evaluate Rule 2 (surrounding geometry) around ``tracks[center_idx]``."""
    if len(tracks) < 4:
        return 0.0, []

    center_id, center_pts = tracks[center_idx]
    tol_s = float(cfg.get("match_tol_s", 0.08))
    radius_h = float(cfg.get("surround_radius_h", 1.85))
    min_count = max(3, int(cfg.get("surround_min_count", 3)))
    min_cov = float(cfg.get("surround_min_coverage_deg", 195.0))
    full_cov = float(cfg.get("surround_full_coverage_deg", 245.0))
    min_frames = max(1, int(cfg.get("surround_min_frames", 4)))

    # Pre-extract timestamps arrays for neighbours
    other_times = [(oid, opts, opts[:, 0]) for j, (oid, opts) in enumerate(tracks) if j != center_idx]

    active_scores: list[float] = []
    involved_neighbours: set[Any] = set()

    for crow in center_pts:
        t, cx, cy, ch = float(crow[0]), float(crow[1]), float(crow[2]), float(crow[3])
        bearings: list[float] = []
        close_ids: list[Any] = []
        for oid, opts, otimes in other_times:
            pos = int(np.searchsorted(otimes, t))
            candidates: list[int] = []
            if pos < len(otimes):
                candidates.append(pos)
            if pos > 0:
                candidates.append(pos - 1)
            if not candidates:
                continue
            best = min(candidates, key=lambda idx: abs(float(otimes[idx]) - t))
            if abs(float(otimes[best]) - t) > tol_s:
                continue
            orow = opts[best]
            ox, oy, oh = float(orow[1]), float(orow[2]), float(orow[3])
            h_pair = max(0.5 * (ch + oh), 1e-6)
            dist_h = math.hypot(ox - cx, oy - cy) / h_pair
            if dist_h <= radius_h:
                bearings.append(math.degrees(math.atan2(oy - cy, ox - cx)))
                close_ids.append(oid)

        if len(close_ids) >= min_count:
            cov = angular_coverage_deg(bearings)
            frame_score = _ramp(cov, min_cov, full_cov)
            if frame_score > 0.0:
                active_scores.append(frame_score)
                involved_neighbours.update(close_ids)

    if len(active_scores) < min_frames:
        return 0.0, []

    involved = [center_id, *sorted(involved_neighbours, key=str)]
    return _clip01(float(np.mean(active_scores))), involved


def _max_directed_follow_streak(
    t: np.ndarray,
    retreater: np.ndarray,
    follower: np.ndarray,
    cfg: Mapping[str, Any],
) -> int:
    min_speed = float(cfg.get("follow_min_speed_h_s", 0.25))
    min_cos = float(cfg.get("follow_min_cos", 0.75))
    max_dist_h = float(cfg.get("follow_max_dist_h", 6.0))

    best_streak = 0
    cur_streak = 0

    for k in range(1, len(t)):
        dt = float(t[k] - t[k - 1])
        if dt <= 1e-6:
            cur_streak = 0
            continue

        h_pair = max(0.5 * (float(retreater[k, 3]) + float(follower[k, 3])), 1e-6)
        dx = float(retreater[k - 1, 1] - follower[k - 1, 1])
        dy = float(retreater[k - 1, 2] - follower[k - 1, 2])
        dist = math.hypot(dx, dy)
        dist_h = dist / h_pair
        if dist <= 1e-6 or dist_h > max_dist_h:
            cur_streak = 0
            continue

        ux, uy = dx / dist, dy / dist
        vx_r = float(retreater[k, 1] - retreater[k - 1, 1]) / (dt * h_pair)
        vy_r = float(retreater[k, 2] - retreater[k - 1, 2]) / (dt * h_pair)
        vx_f = float(follower[k, 1] - follower[k - 1, 1]) / (dt * h_pair)
        vy_f = float(follower[k, 2] - follower[k - 1, 2]) / (dt * h_pair)

        sp_r = math.hypot(vx_r, vy_r)
        sp_f = math.hypot(vx_f, vy_f)
        if sp_r <= 1e-6 or sp_f <= 1e-6:
            cur_streak = 0
            continue

        proj_r = vx_r * ux + vy_r * uy
        proj_f = vx_f * ux + vy_f * uy
        cos_r = proj_r / sp_r
        cos_f = proj_f / sp_f

        if proj_r >= min_speed and proj_f >= min_speed and cos_r >= min_cos and cos_f >= min_cos:
            cur_streak += 1
            best_streak = max(best_streak, cur_streak)
        else:
            cur_streak = 0

    return best_streak


def score_retreat_and_follow(a: np.ndarray, b: np.ndarray, cfg: Mapping[str, Any]) -> float:
    """Evaluate Rule 3 (retreat-and-follow) in both directions for a track pair."""
    tol_s = float(cfg.get("match_tol_s", 0.08))
    min_pts = max(2, int(cfg.get("min_track_points", 3)))
    t, ma, mb = match_pair_timestamps(a, b, tol_s=tol_s)
    if len(t) < min_pts:
        return 0.0

    streak_ab = _max_directed_follow_streak(t, ma, mb, cfg)
    streak_ba = _max_directed_follow_streak(t, mb, ma, cfg)
    best_streak = max(streak_ab, streak_ba)

    min_c = max(1, int(cfg.get("follow_min_consecutive", 6)))
    full_c = max(min_c + 1, int(cfg.get("follow_full_consecutive", 15)))
    if best_streak < min_c:
        return 0.0
    return _clip01(0.70 + 0.30 * _ramp(float(best_streak), float(min_c), float(full_c)))


class RiskPatternDetector(Detector):
    """Rule-based risk-pattern detector on multi-person bounding-box tracks."""

    name: str = "harassment_risk"
    ui_label: str = UI_LABEL

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        self.config: dict[str, Any] = dict(config) if config is not None else load_risk_pattern_config()

    def _compute_confidence(
        self,
        tracks: Sequence[tuple[Any, np.ndarray]],
        segment: Segment,
    ) -> tuple[float, float, int]:
        if not tracks:
            return 0.0, 0.0, 0

        lengths = [len(pts) for _, pts in tracks]
        min_for_id = max(2, int(self.config.get("conf_min_track_steps_for_id", 5)))
        ref_steps = max(2, int(self.config.get("conf_ref_steps", 15)))

        mean_len = float(np.mean(lengths))
        length_term = _clip01(mean_len / float(ref_steps))

        short_frac = sum(1 for ln in lengths if ln < min_for_id) / float(len(lengths))
        id_stability = _clip01(1.0 - 0.6 * short_frac)

        ts = getattr(segment, "timestamps", None) or []
        total_steps = sum(lengths)
        if len(ts) >= 2:
            span = max(float(ts[-1]) - float(ts[0]), 1e-6)
            track_spans = [max(0.0, float(pts[-1, 0]) - float(pts[0, 0])) for _, pts in tracks]
            coverage_term = _clip01(max(track_spans) / span)
        else:
            coverage_term = length_term

        usable_steps = int(max(lengths))
        raw_conf = id_stability * (0.5 * length_term + 0.5 * coverage_term)
        if len(tracks) < 2:
            cap = float(self.config.get("conf_single_track_cap", 0.5))
            raw_conf = min(raw_conf, cap)
        elif total_steps < 4:
            raw_conf = min(raw_conf, 0.35)

        return _clip01(raw_conf), _clip01(id_stability), usable_steps

    def predict(self, segment: Segment) -> DetectorOutput:
        """Predict risk-pattern likelihood in ``[0, 1]`` from ``segment.tracks``."""
        try:
            raw_tracks = getattr(segment, "tracks", None)
            if raw_tracks is None:
                return DetectorOutput(
                    name=self.name,
                    score=0.0,
                    confidence=0.0,
                    meta={
                        "ui_label": self.ui_label,
                        "reason": "no tracks",
                        "rules_fired": [],
                        "involved_ids": [],
                        "rule_scores": {
                            "rapid_approach": 0.0,
                            "surrounding": 0.0,
                            "retreat_and_follow": 0.0,
                        },
                        "track_count": 0,
                        "usable_steps": 0,
                        "id_stability": 0.0,
                    },
                )

            anchor = str(self.config.get("anchor", "center"))
            parsed = _extract_tracks(raw_tracks, anchor=anchor)
            if not parsed:
                return DetectorOutput(
                    name=self.name,
                    score=0.0,
                    confidence=0.0,
                    meta={
                        "ui_label": self.ui_label,
                        "reason": "empty tracks",
                        "rules_fired": [],
                        "involved_ids": [],
                        "rule_scores": {
                            "rapid_approach": 0.0,
                            "surrounding": 0.0,
                            "retreat_and_follow": 0.0,
                        },
                        "track_count": 0,
                        "usable_steps": 0,
                        "id_stability": 0.0,
                    },
                )

            smooth_win = max(1, int(self.config.get("smooth_window", 3)))
            smoothed = [(tid, smooth_trajectory(pts, smooth_win)) for tid, pts in parsed]
            confidence, id_stability, usable_steps = self._compute_confidence(smoothed, segment)

            if len(smoothed) < 2:
                return DetectorOutput(
                    name=self.name,
                    score=0.0,
                    confidence=confidence,
                    meta={
                        "ui_label": self.ui_label,
                        "reason": "fewer than two tracks",
                        "rules_fired": [],
                        "involved_ids": [],
                        "rule_scores": {
                            "rapid_approach": 0.0,
                            "surrounding": 0.0,
                            "retreat_and_follow": 0.0,
                        },
                        "track_count": len(smoothed),
                        "usable_steps": usable_steps,
                        "id_stability": id_stability,
                    },
                )

            fire_th = float(self.config.get("rule_fire_threshold", 0.4))
            r_approach = 0.0
            approach_ids: set[Any] = set()
            r_follow = 0.0
            follow_ids: set[Any] = set()

            for i in range(len(smoothed)):
                id_a, pts_a = smoothed[i]
                for j in range(i + 1, len(smoothed)):
                    id_b, pts_b = smoothed[j]

                    ra = score_rapid_approach(pts_a, pts_b, self.config)
                    r_approach = max(r_approach, ra)
                    if ra >= fire_th:
                        approach_ids.update((id_a, id_b))

                    rf = score_retreat_and_follow(pts_a, pts_b, self.config)
                    r_follow = max(r_follow, rf)
                    if rf >= fire_th:
                        follow_ids.update((id_a, id_b))

            r_surround = 0.0
            surround_ids: set[Any] = set()
            for idx in range(len(smoothed)):
                rs, s_ids = score_surrounding(idx, smoothed, self.config)
                r_surround = max(r_surround, rs)
                if rs >= fire_th:
                    surround_ids.update(s_ids)

            w_app = float(self.config.get("w_approach", 0.90))
            w_sur = float(self.config.get("w_surrounding", 0.95))
            w_fol = float(self.config.get("w_follow", 0.90))
            risk = noisy_or_combine([(w_app, r_approach), (w_sur, r_surround), (w_fol, r_follow)])

            rules_fired: list[str] = []
            involved_all: set[Any] = set()
            if r_approach >= fire_th:
                rules_fired.append("rapid_approach")
                involved_all.update(approach_ids)
            if r_surround >= fire_th:
                rules_fired.append("surrounding")
                involved_all.update(surround_ids)
            if r_follow >= fire_th:
                rules_fired.append("retreat_and_follow")
                involved_all.update(follow_ids)

            return DetectorOutput(
                name=self.name,
                score=_clip01(risk),
                confidence=_clip01(confidence),
                meta={
                    "ui_label": self.ui_label,
                    "rules_fired": rules_fired,
                    "involved_ids": sorted(involved_all, key=str),
                    "rule_scores": {
                        "rapid_approach": round(_clip01(r_approach), 4),
                        "surrounding": round(_clip01(r_surround), 4),
                        "retreat_and_follow": round(_clip01(r_follow), 4),
                    },
                    "track_count": len(smoothed),
                    "usable_steps": usable_steps,
                    "id_stability": round(id_stability, 4),
                },
            )
        except (AttributeError, ArithmeticError, LookupError, RuntimeError, TypeError, ValueError) as exc:  # pragma: no cover
            return DetectorOutput(
                name=self.name,
                score=0.0,
                confidence=0.0,
                meta={"ui_label": self.ui_label, "reason": f"error: {exc}"},
            )


HarassmentRiskDetector = RiskPatternDetector
