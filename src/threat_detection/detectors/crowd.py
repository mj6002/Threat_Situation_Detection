"""Crowd density + optical-flow stampede-condition detector."""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

from threat_detection.types import Detector, DetectorOutput, Segment

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "default.yaml"

_FARNEBACK_KEYS = ("pyr_scale", "levels", "winsize", "iterations", "poly_n", "poly_sigma")

CROWD_FEATURE_NAMES = (
    "speed",
    "speed_rise",
    "divergence",
    "direction_entropy",
    "motion_energy",
    "motion_energy_rise",
)


def motion_energy_stat(prev_gray: np.ndarray, curr_gray: np.ndarray, dt: float) -> float:
    """Compute mean absolute grayscale frame difference per second (robust to large motion)."""
    if prev_gray.size == 0 or curr_gray.size == 0 or prev_gray.shape != curr_gray.shape:
        return 0.0
    if not math.isfinite(dt) or dt <= 0.0:
        return 0.0
    diff = cv2.absdiff(curr_gray, prev_gray)
    val = float(np.mean(diff) / dt)
    return val if math.isfinite(val) else 0.0


def logit(p: float) -> float:
    """Compute ``log(p / (1 - p))`` safely clipped to ``[1e-4, 1 - 1e-4]``."""
    pc = max(1e-4, min(1.0 - 1e-4, float(p)))
    return math.log(pc / (1.0 - pc))


def calibrate_bias(
    bias: float,
    operating_threshold: float,
    target_threshold: float = 0.6,
) -> tuple[float, float]:
    """Shift ``bias`` by ``logit(target_threshold) - logit(operating_threshold)``.

    After shifting, ``sigmoid(new_bias + w·z) >= target_threshold`` is equivalent to
    ``sigmoid(bias + w·z) >= operating_threshold``.
    """
    shift = logit(target_threshold) - logit(operating_threshold)
    return float(bias) + shift, float(shift)


def load_crowd_config(config_path: str | Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load the ``crowd`` configuration section from a YAML file."""
    path = Path(config_path)
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if "crowd" not in data or not isinstance(data["crowd"], dict):
        raise KeyError(f"Missing 'crowd' section in config: {path}")
    return dict(data["crowd"])


def to_gray_small(frame_bgr: np.ndarray, max_width: int) -> np.ndarray:
    """Convert a BGR (or grayscale) frame to grayscale and resize to ``width <= max_width``."""
    if frame_bgr is None or not isinstance(frame_bgr, np.ndarray) or frame_bgr.size == 0:
        return np.empty((0, 0), dtype=np.uint8)

    if frame_bgr.ndim == 2:
        gray = frame_bgr
    elif frame_bgr.ndim == 3 and frame_bgr.shape[2] == 1:
        gray = frame_bgr[:, :, 0]
    elif frame_bgr.ndim == 3 and frame_bgr.shape[2] >= 3:
        gray = cv2.cvtColor(frame_bgr[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        return np.empty((0, 0), dtype=np.uint8)

    height, width = gray.shape[:2]
    if max_width > 0 and width > max_width:
        scale = max_width / float(width)
        new_height = max(1, round(height * scale))
        gray = cv2.resize(gray, (max_width, new_height), interpolation=cv2.INTER_AREA)

    return gray


def dense_flow(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    params: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Compute dense Farneback optical flow of shape ``(H, W, 2)`` between two grayscale frames."""
    if prev_gray.size == 0 or curr_gray.size == 0:
        return np.zeros((0, 0, 2), dtype=np.float32)
    if prev_gray.shape != curr_gray.shape:
        raise ValueError(f"Frame shapes must match, got {prev_gray.shape} and {curr_gray.shape}")

    cfg = load_crowd_config() if params is None else params
    missing = [k for k in _FARNEBACK_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"Missing Farneback config keys: {missing}")

    flow = cv2.calcOpticalFlowFarneback(
        prev_gray,
        curr_gray,
        None,
        pyr_scale=float(cfg["pyr_scale"]),
        levels=int(cfg["levels"]),
        winsize=int(cfg["winsize"]),
        iterations=int(cfg["iterations"]),
        poly_n=int(cfg["poly_n"]),
        poly_sigma=float(cfg["poly_sigma"]),
        flags=0,
    )
    return flow.astype(np.float32, copy=False)


def flow_magnitude_stats(
    flow: np.ndarray,
    min_speed_px_s: float,
    dt: float = 1.0,
) -> tuple[float, float]:
    """Return ``(mean_speed_px_per_sec, moving_fraction)`` for pixels with ``speed >= min_speed_px_s``.

    Raw flow magnitudes (px) are divided by ``dt`` (seconds between frames) first, and then
    thresholded against ``min_speed_px_s``. Applying the threshold after ``dt`` normalisation makes
    moving-pixel selection consistent across dense and sparse sampling rates. Returns ``(0.0, 0.0)``
    when no pixel reaches ``min_speed_px_s`` or inputs are empty/non-positive ``dt``.
    """
    if flow.size == 0 or flow.ndim != 3 or flow.shape[2] != 2:
        return 0.0, 0.0
    if not math.isfinite(dt) or dt <= 0.0:
        return 0.0, 0.0

    speed_map = np.hypot(flow[..., 0], flow[..., 1]) / dt
    moving = np.isfinite(speed_map) & (speed_map >= min_speed_px_s)
    moving_count = int(np.count_nonzero(moving))
    if moving_count == 0 or speed_map.size == 0:
        return 0.0, 0.0

    mean_speed = float(np.mean(speed_map[moving]))
    moving_fraction = float(moving_count / speed_map.size)
    if not (math.isfinite(mean_speed) and math.isfinite(moving_fraction)):
        return 0.0, 0.0
    return mean_speed, moving_fraction


def flow_divergence(
    flow: np.ndarray,
    moving_mask: np.ndarray,
    dt: float,
    blur_ksize: int = 5,
    scale: float = 4.0,
) -> float:
    """Compute scaled positive optical-flow divergence ``max(0, mean(du/dx + dv/dy)) * scale``."""
    if flow.size == 0 or flow.ndim != 3 or flow.shape[2] != 2:
        return 0.0
    if not math.isfinite(dt) or dt <= 0.0:
        return 0.0
    if flow.shape[0] < 2 or flow.shape[1] < 2:
        return 0.0
    if not np.any(moving_mask):
        return 0.0

    u = (flow[..., 0] / dt).astype(np.float32, copy=False)
    v = (flow[..., 1] / dt).astype(np.float32, copy=False)

    k = max(1, int(blur_ksize))
    if k % 2 == 0:
        k += 1
    if k > 1:
        u = cv2.GaussianBlur(u, (k, k), 0)
        v = cv2.GaussianBlur(v, (k, k), 0)

    du_dx = np.gradient(u, axis=1)
    dv_dy = np.gradient(v, axis=0)
    div = du_dx + dv_dy

    valid = moving_mask & np.isfinite(div)
    if not np.any(valid):
        return 0.0

    mean_div = float(np.mean(div[valid]))
    if not math.isfinite(mean_div):
        return 0.0
    return float(min(1.0, max(0.0, mean_div) * float(scale)))


def flow_direction_entropy(
    flow: np.ndarray,
    speed_map: np.ndarray,
    moving_mask: np.ndarray,
    bins: int = 12,
) -> float:
    """Compute magnitude-weighted Shannon entropy of flow angles, normalised to ``[0, 1]``."""
    if flow.size == 0 or bins <= 1 or not np.any(moving_mask):
        return 0.0

    valid = moving_mask & np.isfinite(speed_map) & np.isfinite(flow[..., 0]) & np.isfinite(flow[..., 1])
    if not np.any(valid):
        return 0.0

    angles = np.mod(np.arctan2(flow[..., 1][valid], flow[..., 0][valid]), 2.0 * np.pi)
    weights = speed_map[valid]
    hist, _ = np.histogram(angles, bins=int(bins), range=(0.0, 2.0 * np.pi), weights=weights)
    total = float(np.sum(hist))
    if not math.isfinite(total) or total <= 0.0:
        return 0.0

    probs = hist / total
    nonzero = probs[probs > 0.0]
    entropy = -float(np.sum(nonzero * np.log(nonzero))) / math.log(int(bins))
    if not math.isfinite(entropy):
        return 0.0
    return float(max(0.0, min(1.0, entropy)))


def _sigmoid(x: float) -> float:
    """Numerically stable logistic sigmoid mapped to ``[0.0, 1.0]``."""
    if not math.isfinite(x):
        return 0.0
    if x >= 0.0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


def _clip01(value: float) -> float:
    """Clamp a finite float into ``[0.0, 1.0]``, returning ``0.0`` on NaN/inf."""
    if not math.isfinite(value):
        return 0.0
    return float(max(0.0, min(1.0, value)))


def compute_speed_rise(
    speed: float,
    baseline_mean: float,
    baseline_std: float,
    has_baseline: bool,
    std_floor: float,
    rise_clip: float,
) -> float:
    """Compute clipped z-score of ``speed`` against the rolling baseline."""
    if not has_baseline:
        return 0.0
    raw_rise = (speed - baseline_mean) / (baseline_std + std_floor)
    return float(max(-rise_clip, min(rise_clip, raw_rise)))


def compute_crowd_score(
    speed: float,
    speed_rise: float,
    divergence: float,
    direction_entropy: float,
    config: Mapping[str, Any],
    motion_energy: float = 0.0,
    motion_energy_rise: float = 0.0,
) -> tuple[float, dict[str, float]]:
    """Compute logistic crowd threat score in ``[0, 1]`` and per-feature logit contributions.

    Uses ``config["model"]`` (learned standardised logistic regression weights) when present and
    enabled; otherwise falls back to the provisional v1 weighted sum. Shared by ``CrowdDetector``
    and the evaluation/tuning scripts so inference and tuning evaluate the exact same formula.
    """
    model = config.get("model")
    if isinstance(model, Mapping) and model.get("enabled", True) and model.get("weights"):
        feature_map = {
            "speed": float(speed),
            "speed_rise": float(speed_rise),
            "divergence": float(divergence),
            "direction_entropy": float(direction_entropy),
            "motion_energy": float(motion_energy),
            "motion_energy_rise": float(motion_energy_rise),
        }
        names = list(model.get("feature_names", CROWD_FEATURE_NAMES))
        means = list(model["means"])
        stds = list(model["stds"])
        weights = list(model["weights"])
        bias = float(model["bias"])

        logit_val = bias
        contributions: dict[str, float] = {"bias": bias}
        for name, mean_v, std_v, weight_v in zip(names, means, stds, weights):
            z = (feature_map[name] - float(mean_v)) / max(float(std_v), 1e-6)
            contrib = float(weight_v) * z
            contributions[name] = contrib
            logit_val += contrib
        return _clip01(_sigmoid(logit_val)), contributions

    abs_speed_ref = max(1e-6, float(config["abs_speed_ref"]))
    abs_speed_term = min(max(0.0, speed) / abs_speed_ref, 1.0)

    bias = float(config["score_bias"])
    c_rise = float(config["w_rise"]) * max(speed_rise, 0.0)
    c_div = float(config["w_div"]) * divergence
    c_ent = float(config["w_ent"]) * direction_entropy
    c_abs = float(config["w_abs"]) * abs_speed_term

    score = _clip01(_sigmoid(bias + c_rise + c_div + c_ent + c_abs))
    contributions = {
        "bias": bias,
        "speed_rise": c_rise,
        "divergence": c_div,
        "direction_entropy": c_ent,
        "abs_speed": c_abs,
    }
    return score, contributions


class CrowdDetector(Detector):
    """Optical-flow + motion-energy crowd and stampede detector with rolling baselines."""

    name = "crowd"

    def __init__(self, config: Mapping[str, Any] | None = None) -> None:
        base = load_crowd_config()
        if config is not None:
            section = config["crowd"] if "crowd" in config and isinstance(config["crowd"], Mapping) else config
            base.update(dict(section))
        self.config: dict[str, Any] = base
        maxlen = max(1, int(self.config["baseline_window"]))
        self._baseline: deque[float] = deque(maxlen=maxlen)
        self._energy_baseline: deque[float] = deque(maxlen=maxlen)

    def reset(self) -> None:
        """Clear the rolling baseline speed and motion-energy histories between videos."""
        self._baseline.clear()
        self._energy_baseline.clear()

    def _baseline_stats(self) -> tuple[float, float, bool]:
        """Return ``(baseline_mean, baseline_std, warmed_up)`` from current baseline history."""
        warmup_segments = int(self.config["warmup_segments"])
        warmed_up = len(self._baseline) >= warmup_segments
        if not self._baseline:
            return 0.0, 0.0, warmed_up
        arr = np.asarray(self._baseline, dtype=np.float64)
        return float(np.mean(arr)), float(np.std(arr)), warmed_up

    def _energy_baseline_stats(self) -> tuple[float, float]:
        """Return ``(energy_baseline_mean, energy_baseline_std)`` from current history."""
        if not self._energy_baseline:
            return 0.0, 0.0
        arr = np.asarray(self._energy_baseline, dtype=np.float64)
        return float(np.mean(arr)), float(np.std(arr))

    def _empty_output(self, reason: str) -> DetectorOutput:
        """Build a safe zero-score, zero-confidence output with all standard meta keys."""
        baseline_mean, baseline_std, warmed_up = self._baseline_stats()
        energy_mean, energy_std = self._energy_baseline_stats()
        return DetectorOutput(
            name=self.name,
            score=0.0,
            confidence=0.0,
            meta={
                "reason": reason,
                "speed": 0.0,
                "speed_rise": 0.0,
                "divergence": 0.0,
                "direction_entropy": 0.0,
                "motion_energy": 0.0,
                "motion_energy_rise": 0.0,
                "moving_fraction": 0.0,
                "valid_pairs": 0,
                "warmed_up": warmed_up,
                "baseline_mean": baseline_mean,
                "baseline_std": baseline_std,
                "energy_baseline_mean": energy_mean,
                "energy_baseline_std": energy_std,
                "contributions": {
                    "bias": 0.0,
                    "speed_rise": 0.0,
                    "divergence": 0.0,
                    "direction_entropy": 0.0,
                    "abs_speed": 0.0,
                },
            },
        )

    def predict(self, segment: Segment) -> DetectorOutput:
        """Compute optical-flow threat score and confidence for one ``Segment``."""
        try:
            return self._predict_impl(segment)
        except Exception as exc:  # noqa: BLE001 - detectors must never raise
            return self._empty_output(f"error: {exc}")

    def _predict_impl(self, segment: Segment) -> DetectorOutput:
        if segment is None or not segment.frames or not segment.timestamps:
            return self._empty_output("empty segment")

        num_items = min(len(segment.frames), len(segment.timestamps))
        if num_items < 2:
            return self._empty_output("fewer than 2 frames")

        expected_pairs = num_items - 1
        max_width = int(self.config["max_width"])
        min_speed = float(self.config["min_speed_px_s"])
        blur_ksize = int(self.config["divergence_blur_ksize"])
        div_scale = float(self.config["divergence_scale"])
        entropy_bins = int(self.config["entropy_bins"])

        pair_speeds: list[float] = []
        pair_divs: list[float] = []
        pair_ents: list[float] = []
        pair_fracs: list[float] = []
        pair_energies: list[float] = []

        for idx in range(expected_pairs):
            frame_prev = segment.frames[idx]
            frame_curr = segment.frames[idx + 1]
            t_prev = segment.timestamps[idx]
            t_curr = segment.timestamps[idx + 1]

            if frame_prev is None or frame_curr is None:
                continue
            if not (isinstance(t_prev, (int, float)) and isinstance(t_curr, (int, float))):
                continue
            if not (math.isfinite(float(t_prev)) and math.isfinite(float(t_curr))):
                continue

            dt = float(t_curr) - float(t_prev)
            if dt <= 0.0:
                continue

            gray_prev = to_gray_small(np.asarray(frame_prev), max_width=max_width)
            gray_curr = to_gray_small(np.asarray(frame_curr), max_width=max_width)
            if gray_prev.size == 0 or gray_curr.size == 0 or gray_prev.shape != gray_curr.shape:
                continue

            flow = dense_flow(gray_prev, gray_curr, self.config)
            if flow.size == 0:
                continue

            speed, moving_frac = flow_magnitude_stats(flow, min_speed_px_s=min_speed, dt=dt)
            speed_map = np.hypot(flow[..., 0], flow[..., 1]) / dt
            moving_mask = np.isfinite(speed_map) & (speed_map >= min_speed)

            div = flow_divergence(flow, moving_mask, dt=dt, blur_ksize=blur_ksize, scale=div_scale)
            ent = flow_direction_entropy(flow, speed_map, moving_mask, bins=entropy_bins)
            energy = motion_energy_stat(gray_prev, gray_curr, dt=dt)

            pair_speeds.append(speed)
            pair_divs.append(div)
            pair_ents.append(ent)
            pair_fracs.append(moving_frac)
            pair_energies.append(energy)

        valid_pairs = len(pair_speeds)
        if valid_pairs < 1:
            return self._empty_output("no valid frame pairs")

        speed = float(np.mean(pair_speeds))
        divergence = float(np.mean(pair_divs))
        direction_entropy = float(np.mean(pair_ents))
        moving_fraction = float(np.mean(pair_fracs))
        motion_energy = float(np.mean(pair_energies))

        baseline_mean, baseline_std, warmed_up = self._baseline_stats()
        energy_mean, energy_std = self._energy_baseline_stats()
        rise_clip = float(self.config["speed_rise_clip"])
        speed_rise = compute_speed_rise(
            speed=speed,
            baseline_mean=baseline_mean,
            baseline_std=baseline_std,
            has_baseline=bool(self._baseline),
            std_floor=float(self.config["baseline_min_std"]),
            rise_clip=rise_clip,
        )
        motion_energy_rise = compute_speed_rise(
            speed=motion_energy,
            baseline_mean=energy_mean,
            baseline_std=energy_std,
            has_baseline=bool(self._energy_baseline),
            std_floor=float(self.config.get("energy_baseline_min_std", 1.0)),
            rise_clip=rise_clip,
        )
        score, contributions = compute_crowd_score(
            speed=speed,
            speed_rise=speed_rise,
            divergence=divergence,
            direction_entropy=direction_entropy,
            config=self.config,
            motion_energy=motion_energy,
            motion_energy_rise=motion_energy_rise,
        )

        cov_min = float(self.config["confidence_min_coverage"])
        cov_ref = max(1e-6, float(self.config["confidence_coverage_ref"]))
        coverage_term = cov_min + (1.0 - cov_min) * min(moving_fraction / cov_ref, 1.0)
        pairs_term = valid_pairs / float(expected_pairs)
        warmup_term = 1.0 if warmed_up else float(self.config["confidence_warmup_factor"])
        confidence = _clip01(coverage_term * pairs_term * warmup_term)

        if score < float(self.config["baseline_update_max_score"]):
            self._baseline.append(speed)
            self._energy_baseline.append(motion_energy)

        return DetectorOutput(
            name=self.name,
            score=score,
            confidence=confidence,
            meta={
                "speed": speed,
                "speed_rise": speed_rise,
                "divergence": divergence,
                "direction_entropy": direction_entropy,
                "motion_energy": motion_energy,
                "motion_energy_rise": motion_energy_rise,
                "moving_fraction": moving_fraction,
                "valid_pairs": valid_pairs,
                "warmed_up": warmed_up,
                "baseline_mean": baseline_mean,
                "baseline_std": baseline_std,
                "energy_baseline_mean": energy_mean,
                "energy_baseline_std": energy_std,
                "contributions": contributions,
            },
        )
