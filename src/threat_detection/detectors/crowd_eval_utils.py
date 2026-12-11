"""Evaluation and tuning helpers for the crowd detector (outside A's evaluation/ package)."""
from __future__ import annotations

import csv
import math
from collections import defaultdict, deque
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from threat_detection.alerts.temporal import PersistenceAlerter
from threat_detection.detectors.crowd import compute_crowd_score, compute_speed_rise
from threat_detection.evaluation.metrics import false_alarms_per_hour
from threat_detection.io.video import iter_segments, sample_frames
from threat_detection.types import Segment


def iter_sliding_segments(
    path: str,
    every_seconds: float = 0.5,
    frames_per_segment: int = 6,
    hop_seconds: float = 0.5,
) -> Iterator[Segment]:
    """Yield fixed-length ``Segment`` windows starting every ``hop_seconds``.

    Uses ``io.video.sample_frames`` so sampled frames and timestamps match ``io.video.iter_segments``.
    When ``hop_seconds <= 0``, delegates directly to ``iter_segments`` (non-overlapping).
    """
    if hop_seconds <= 0.0:
        yield from iter_segments(path, every_seconds=every_seconds, frames_per_segment=frames_per_segment)
        return

    hop_steps = max(1, round(hop_seconds / every_seconds))
    buf_frames: deque[object] = deque()
    buf_stamps: deque[float] = deque()
    skip = 0

    for t, frame in sample_frames(path, every_seconds=every_seconds):
        if skip > 0:
            skip -= 1
            continue
        buf_frames.append(frame)
        buf_stamps.append(t)
        if len(buf_frames) == frames_per_segment:
            yield Segment(frames=list(buf_frames), timestamps=list(buf_stamps))
            if hop_steps >= frames_per_segment:
                buf_frames.clear()
                buf_stamps.clear()
                skip = hop_steps - frames_per_segment
            else:
                for _ in range(hop_steps):
                    buf_frames.popleft()
                    buf_stamps.popleft()


def load_events_csv(events_path: Path) -> list[dict[str, Any]]:
    """Read clip event annotations, skipping blank lines and ``#`` comment lines."""
    rows: list[dict[str, Any]] = []
    with events_path.open("r", encoding="utf-8") as fh:
        filtered = [line for line in fh if line.strip() and not line.lstrip().startswith("#")]
    if not filtered:
        return rows

    reader = csv.DictReader(filtered)
    for raw in reader:
        clip_path = (raw.get("clip_path") or "").strip()
        if not clip_path or clip_path.startswith("#"):
            continue
        scene_id = (raw.get("scene_id") or "").strip()
        start_raw = (raw.get("abnormal_start_s") or "").strip()
        end_raw = (raw.get("abnormal_end_s") or "").strip()
        rows.append(
            {
                "clip_path": clip_path,
                "scene_id": scene_id,
                "abnormal_start_s": float(start_raw) if start_raw else None,
                "abnormal_end_s": float(end_raw) if end_raw else None,
            }
        )
    return rows


def load_csv_dicts(path: Path) -> list[dict[str, str]]:
    """Read a standard CSV file into a list of string dictionaries."""
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def join_scores_and_labels(
    score_rows: Sequence[Mapping[str, Any]],
    label_rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Join cached score rows with segment label rows on ``(clip_path, seg_idx)``."""
    label_map: dict[tuple[str, int], int] = {}
    for lr in label_rows:
        key = (str(lr["clip_path"]).strip(), int(lr["seg_idx"]))
        label_map[key] = int(lr["label"])

    joined: list[dict[str, Any]] = []
    for sr in score_rows:
        clip = str(sr["clip_path"]).strip()
        seg_idx = int(sr["seg_idx"])
        key = (clip, seg_idx)
        if key not in label_map:
            raise KeyError(f"Missing label for segment {key}")
        merged = dict(sr)
        merged["label"] = label_map[key]
        joined.append(merged)
    return joined


def label_segment_interval(
    seg_start: float,
    seg_end: float,
    abnormal_start_s: float | None,
    abnormal_end_s: float | None,
    min_overlap: float = 0.5,
) -> int:
    """Return 1 if ``[seg_start, seg_end]`` overlaps the abnormal interval by ``>= min_overlap``."""
    if abnormal_start_s is None:
        return 0
    end_bound = math.inf if abnormal_end_s is None else float(abnormal_end_s)
    if end_bound < abnormal_start_s:
        return 0

    seg_dur = seg_end - seg_start
    if seg_dur <= 0.0:
        return 1 if abnormal_start_s <= seg_start <= end_bound else 0

    overlap = max(0.0, min(seg_end, end_bound) - max(seg_start, abnormal_start_s))
    return 1 if (overlap / seg_dur) >= min_overlap else 0


def compute_classification_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> dict[str, Any]:
    """Compute per-class (normal=0, abnormal=1) precision, recall, F1 and confusion counts."""
    if not y_true:
        empty_cls = {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 0}
        return {
            "count": 0,
            "normal": dict(empty_cls),
            "abnormal": dict(empty_cls),
            "confusion_matrix": {"tn": 0, "fp": 0, "fn": 0, "tp": 0},
        }

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "count": len(y_true),
        "normal": {
            "precision": float(prec[0]),
            "recall": float(rec[0]),
            "f1": float(f1[0]),
            "support": int(sup[0]),
        },
        "abnormal": {
            "precision": float(prec[1]),
            "recall": float(rec[1]),
            "f1": float(f1[1]),
            "support": int(sup[1]),
        },
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def compute_false_alarms_per_hour_by_clip(
    rows: Sequence[Mapping[str, Any]],
    pred_flags: Sequence[int],
    events_by_clip: Mapping[str, Mapping[str, Any]],
) -> float:
    """Compute false alarms per hour across clips using ``evaluation.metrics.false_alarms_per_hour``."""
    if not rows:
        return 0.0

    grouped: dict[str, list[tuple[Mapping[str, Any], int]]] = defaultdict(list)
    for row, pred in zip(rows, pred_flags):
        grouped[str(row["clip_path"])].append((row, int(pred)))

    alert_times: list[float] = []
    true_windows: list[tuple[float, float]] = []
    offset_s = 0.0

    for clip_path, items in grouped.items():
        items_sorted = sorted(items, key=lambda pair: float(pair[0]["start"]))
        clip_end = max(float(r["end"]) for r, _ in items_sorted)
        clip_duration = max(clip_end, 0.0)
        if clip_duration <= 0.0:
            continue

        for r, pred in items_sorted:
            if pred == 1:
                alert_times.append(offset_s + float(r["end"]))

        ev = events_by_clip.get(clip_path)
        if ev is not None and ev.get("abnormal_start_s") is not None:
            ab_start = float(ev["abnormal_start_s"])
            ab_end = clip_end if ev.get("abnormal_end_s") is None else float(ev["abnormal_end_s"])
            true_windows.append((offset_s + ab_start, offset_s + ab_end))

        offset_s += clip_duration

    if offset_s <= 0.0:
        return 0.0
    return float(false_alarms_per_hour(alert_times, true_windows, video_hours=offset_s / 3600.0))


def check_segment_label_counts(
    rows: Sequence[Mapping[str, Any]],
    min_abnormal: int = 3,
    truncated_clips: Sequence[str] = (),
) -> tuple[list[dict[str, Any]], list[str]]:
    """Verify per-clip normal/abnormal segment counts, allowing explicit truncated exceptions.

    Returns ``(per_clip_counts, warnings)`` and raises ``ValueError`` if any non-excepted clip
    has fewer than ``min_abnormal`` abnormal segments, or if any excepted clip has 0 abnormal
    segments.
    """
    grouped: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        grouped[str(r["clip_path"])].append(int(r["label"]))

    excepted = {Path(c).name for c in truncated_clips} | {str(c) for c in truncated_clips}
    summary: list[dict[str, Any]] = []
    warnings: list[str] = []
    failures: list[str] = []

    for clip_path, labels in grouped.items():
        clip_name = Path(clip_path).name
        normal_cnt = labels.count(0)
        abn_cnt = labels.count(1)
        is_excepted = clip_path in excepted or clip_name in excepted
        summary.append(
            {
                "clip_path": clip_path,
                "clip_name": clip_name,
                "total": len(labels),
                "normal": normal_cnt,
                "abnormal": abn_cnt,
                "truncated_exception": is_excepted,
            }
        )
        if abn_cnt < min_abnormal:
            if is_excepted and abn_cnt >= 1:
                warnings.append(
                    f"WARNING: excepted truncated clip {clip_name} has {abn_cnt} abnormal segment(s) (< {min_abnormal})."
                )
            else:
                failures.append(f"{clip_name}: abnormal={abn_cnt} (< {min_abnormal})")

    if failures:
        raise ValueError("Segment label sanity check failed: " + ", ".join(failures))
    return summary, warnings


def compute_clip_latencies(
    rows: Sequence[Mapping[str, Any]],
    events_by_clip: Mapping[str, Mapping[str, Any]],
    score_threshold: float,
    alerts_cfg: Mapping[str, Any] | None = None,
    score_key: str = "score",
    truncated_clips: Sequence[str] = (),
) -> dict[str, Any]:
    """Compute segment-level and PersistenceAlerter-level detection latency per clip."""
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["clip_path"])].append(row)

    truncated_set = {Path(c).name for c in truncated_clips} | {str(c) for c in truncated_clips}
    per_clip: list[dict[str, Any]] = []
    seg_latencies: list[float] = []
    alert_latencies: list[float] = []
    seg_latencies_no_trunc: list[float] = []
    alert_latencies_no_trunc: list[float] = []
    seg_misses = 0
    alert_misses = 0
    seg_misses_no_trunc = 0
    alert_misses_no_trunc = 0
    total_events = 0
    total_events_no_trunc = 0

    for clip_path, clip_rows in sorted(grouped.items()):
        ev = events_by_clip.get(clip_path)
        if ev is None or ev.get("abnormal_start_s") is None:
            continue
        ab_start = float(ev["abnormal_start_s"])
        ab_end = math.inf if ev.get("abnormal_end_s") is None else float(ev["abnormal_end_s"])
        is_trunc = clip_path in truncated_set or Path(clip_path).name in truncated_set
        total_events += 1
        if not is_trunc:
            total_events_no_trunc += 1

        ordered = sorted(clip_rows, key=lambda r: float(r["start"]))
        seg_lat: float | None = None
        for r in ordered:
            seg_start = float(r["start"])
            seg_end = float(r["end"])
            if seg_end < ab_start or seg_start > ab_end:
                continue
            if float(r[score_key]) >= score_threshold:
                seg_lat = max(0.0, seg_end - ab_start)
                break

        if seg_lat is None:
            seg_misses += 1
            if not is_trunc:
                seg_misses_no_trunc += 1
        else:
            seg_latencies.append(seg_lat)
            if not is_trunc:
                seg_latencies_no_trunc.append(seg_lat)

        alert_lat: float | None = None
        if alerts_cfg is not None:
            alerter = PersistenceAlerter(
                threshold=float(alerts_cfg["threshold"]),
                min_consecutive=int(alerts_cfg["min_consecutive"]),
                cooldown_seconds=float(alerts_cfg["cooldown_seconds"]),
            )
            for r in ordered:
                seg_start = float(r["start"])
                seg_end = float(r["end"])
                fired = alerter.update(float(r[score_key]), seg_end)
                if fired and seg_end >= ab_start and seg_start <= ab_end and alert_lat is None:
                    alert_lat = max(0.0, seg_end - ab_start)

            if alert_lat is None:
                alert_misses += 1
                if not is_trunc:
                    alert_misses_no_trunc += 1
            else:
                alert_latencies.append(alert_lat)
                if not is_trunc:
                    alert_latencies_no_trunc.append(alert_lat)

        per_clip.append(
            {
                "clip_path": clip_path,
                "abnormal_start_s": ab_start,
                "truncated": is_trunc,
                "note": "truncated panic (about 2 s of footage)" if is_trunc else None,
                "segment_latency_s": seg_lat,
                "segment_miss": seg_lat is None,
                "alert_latency_s": alert_lat,
                "alert_miss": (alert_lat is None) if alerts_cfg is not None else None,
            }
        )

    return {
        "total_events": total_events,
        "segment_mean_latency_s": float(np.mean(seg_latencies)) if seg_latencies else None,
        "segment_misses": seg_misses,
        "alert_mean_latency_s": float(np.mean(alert_latencies)) if alert_latencies else None,
        "alert_misses": alert_misses if alerts_cfg is not None else None,
        "without_truncated": {
            "total_events": total_events_no_trunc,
            "segment_mean_latency_s": float(np.mean(seg_latencies_no_trunc)) if seg_latencies_no_trunc else None,
            "segment_misses": seg_misses_no_trunc,
            "alert_mean_latency_s": float(np.mean(alert_latencies_no_trunc)) if alert_latencies_no_trunc else None,
            "alert_misses": alert_misses_no_trunc if alerts_cfg is not None else None,
        },
        "per_clip": per_clip,
    }


def leave_one_scene_out_splits(
    rows: Sequence[Mapping[str, Any]],
) -> list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]]:
    """Return ``[(held_out_scene, tune_rows, test_rows), ...]`` with zero scene overlap."""
    scenes = sorted({str(r["scene_id"]) for r in rows})
    splits: list[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]] = []
    for held_out in scenes:
        tune_rows = [dict(r) for r in rows if str(r["scene_id"]) != held_out]
        test_rows = [dict(r) for r in rows if str(r["scene_id"]) == held_out]
        splits.append((held_out, tune_rows, test_rows))
    return splits


def evaluate_predictions(
    rows: Sequence[Mapping[str, Any]],
    events_by_clip: Mapping[str, Mapping[str, Any]],
    threshold: float,
    min_confidence: float,
    alerts_cfg: Mapping[str, Any] | None = None,
    score_key: str = "score",
    apply_confidence_gate: bool = True,
    truncated_clips: Sequence[str] = (),
) -> dict[str, Any]:
    """Evaluate segment metrics (both low-confidence modes), FA/hr, latency, and inference ms."""
    y_true = [int(r["label"]) for r in rows]
    scores = [float(r[score_key]) for r in rows]
    confs = [float(r.get("confidence", 1.0)) for r in rows]

    if apply_confidence_gate:
        pred_no_alert = [1 if (s >= threshold and c >= min_confidence) else 0 for s, c in zip(scores, confs)]
        kept_indices = [i for i, c in enumerate(confs) if c >= min_confidence]
    else:
        pred_no_alert = [1 if s >= threshold else 0 for s in scores]
        kept_indices = list(range(len(rows)))

    excluded_count = len(rows) - len(kept_indices)
    y_true_excl = [y_true[i] for i in kept_indices]
    y_pred_excl = [1 if scores[i] >= threshold else 0 for i in kept_indices]

    metrics_as_no_alert = compute_classification_metrics(y_true, pred_no_alert)
    metrics_excluded = compute_classification_metrics(y_true_excl, y_pred_excl)
    fa_per_hour = compute_false_alarms_per_hour_by_clip(rows, pred_no_alert, events_by_clip)
    latency = compute_clip_latencies(
        rows,
        events_by_clip,
        score_threshold=threshold,
        alerts_cfg=alerts_cfg,
        score_key=score_key,
        truncated_clips=truncated_clips,
    )

    inf_times = [float(r["inference_ms"]) for r in rows if "inference_ms" in r and r["inference_ms"] != ""]
    inf_summary = {
        "mean_ms": float(np.mean(inf_times)) if inf_times else None,
        "p95_ms": float(np.percentile(inf_times, 95)) if inf_times else None,
    }

    return {
        "low_conf_as_no_alert": metrics_as_no_alert,
        "exclude_low_conf": {
            **metrics_excluded,
            "excluded_count": excluded_count,
            "total_segments": len(rows),
        },
        "false_alarms_per_hour": fa_per_hour,
        "latency": latency,
        "inference_ms": inf_summary,
    }


def rescore_rows_with_config(
    rows: Sequence[Mapping[str, Any]],
    candidate_cfg: Mapping[str, Any],
) -> list[float]:
    """Recompute scores over cached segment features, simulating the per-clip rolling baseline."""
    by_clip: dict[str, list[tuple[int, Mapping[str, Any]]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        by_clip[str(row["clip_path"])].append((idx, row))

    scores = [0.0] * len(rows)
    window = max(1, int(candidate_cfg["baseline_window"]))
    std_floor = float(candidate_cfg["baseline_min_std"])
    energy_std_floor = float(candidate_cfg.get("energy_baseline_min_std", 1.0))
    rise_clip = float(candidate_cfg["speed_rise_clip"])
    update_max = float(candidate_cfg["baseline_update_max_score"])

    for items in by_clip.values():
        items.sort(key=lambda pair: int(pair[0]) if "seg_idx" not in pair[1] else int(pair[1]["seg_idx"]))
        baseline: deque[float] = deque(maxlen=window)
        energy_baseline: deque[float] = deque(maxlen=window)
        for orig_idx, row in items:
            valid_pairs = int(row.get("valid_pairs", 1))
            if valid_pairs < 1:
                scores[orig_idx] = 0.0
                continue
            speed = float(row["speed"])
            div = float(row["divergence"])
            ent = float(row["direction_entropy"])
            energy = float(row.get("motion_energy", 0.0))

            if baseline:
                arr = np.asarray(baseline, dtype=np.float64)
                b_mean = float(np.mean(arr))
                b_std = float(np.std(arr))
            else:
                b_mean = 0.0
                b_std = 0.0

            if energy_baseline:
                earr = np.asarray(energy_baseline, dtype=np.float64)
                e_mean = float(np.mean(earr))
                e_std = float(np.std(earr))
            else:
                e_mean = 0.0
                e_std = 0.0

            speed_rise = compute_speed_rise(
                speed=speed,
                baseline_mean=b_mean,
                baseline_std=b_std,
                has_baseline=bool(baseline),
                std_floor=std_floor,
                rise_clip=rise_clip,
            )
            motion_energy_rise = compute_speed_rise(
                speed=energy,
                baseline_mean=e_mean,
                baseline_std=e_std,
                has_baseline=bool(energy_baseline),
                std_floor=energy_std_floor,
                rise_clip=rise_clip,
            )
            score, _ = compute_crowd_score(
                speed=speed,
                speed_rise=speed_rise,
                divergence=div,
                direction_entropy=ent,
                config=candidate_cfg,
                motion_energy=energy,
                motion_energy_rise=motion_energy_rise,
            )
            scores[orig_idx] = score
            if score < update_max:
                baseline.append(speed)
                energy_baseline.append(energy)

    return scores

