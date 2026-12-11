#!/usr/bin/env python3
"""Leave-one-scene-out evaluation of CrowdDetector vs. a speed-only baseline."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from threat_detection.detectors.crowd_eval_utils import (
    compute_classification_metrics,
    compute_clip_latencies,
    compute_false_alarms_per_hour_by_clip,
    evaluate_predictions,
    join_scores_and_labels,
    leave_one_scene_out_splits,
    load_csv_dicts,
    load_events_csv,
    rescore_rows_with_config,
)


def select_best_speed_threshold(
    tune_rows: Sequence[Mapping[str, Any]],
    events_by_clip: Mapping[str, Mapping[str, Any]],
) -> float:
    """Choose a speed-only baseline threshold on ``tune_rows`` maximizing abnormal F1 (tie-break: lower FA/hr)."""
    speeds = sorted({float(r.get("baseline_speed", r["speed"])) for r in tune_rows})
    if not speeds:
        return 0.0

    if len(speeds) > 50:
        candidates = [float(v) for v in np.unique(np.quantile(speeds, np.linspace(0.0, 1.0, 50)))]
    else:
        candidates = speeds

    y_true = [int(r["label"]) for r in tune_rows]
    row_speeds = [float(r.get("baseline_speed", r["speed"])) for r in tune_rows]

    best_thresh = candidates[0]
    best_key = (-1.0, float("-inf"))

    for cand in candidates:
        y_pred = [1 if s >= cand else 0 for s in row_speeds]
        metrics = compute_classification_metrics(y_true, y_pred)
        ab_f1 = float(metrics["abnormal"]["f1"])
        fa_hr = compute_false_alarms_per_hour_by_clip(tune_rows, y_pred, events_by_clip)
        key = (ab_f1, -fa_hr)
        if key > best_key:
            best_key = key
            best_thresh = cand

    return float(best_thresh)


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None]
    return float(np.mean(valid)) if valid else None


def _summarize_fold_means(fold_evals: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Average key test metrics across leave-one-scene-out folds."""
    if not fold_evals:
        return {}
    return {
        "low_conf_as_no_alert": {
            "normal_precision": float(np.mean([f["low_conf_as_no_alert"]["normal"]["precision"] for f in fold_evals])),
            "normal_recall": float(np.mean([f["low_conf_as_no_alert"]["normal"]["recall"] for f in fold_evals])),
            "normal_f1": float(np.mean([f["low_conf_as_no_alert"]["normal"]["f1"] for f in fold_evals])),
            "abnormal_precision": float(
                np.mean([f["low_conf_as_no_alert"]["abnormal"]["precision"] for f in fold_evals])
            ),
            "abnormal_recall": float(np.mean([f["low_conf_as_no_alert"]["abnormal"]["recall"] for f in fold_evals])),
            "abnormal_f1": float(np.mean([f["low_conf_as_no_alert"]["abnormal"]["f1"] for f in fold_evals])),
        },
        "exclude_low_conf": {
            "normal_f1": float(np.mean([f["exclude_low_conf"]["normal"]["f1"] for f in fold_evals])),
            "abnormal_f1": float(np.mean([f["exclude_low_conf"]["abnormal"]["f1"] for f in fold_evals])),
            "excluded_count_total": int(sum(f["exclude_low_conf"]["excluded_count"] for f in fold_evals)),
        },
        "false_alarms_per_hour": float(np.mean([f["false_alarms_per_hour"] for f in fold_evals])),
        "segment_mean_latency_s": _mean_or_none([f["latency"]["segment_mean_latency_s"] for f in fold_evals]),
        "segment_misses_total": int(sum(f["latency"]["segment_misses"] for f in fold_evals)),
        "alert_mean_latency_s": _mean_or_none([f["latency"]["alert_mean_latency_s"] for f in fold_evals]),
        "alert_misses_total": (
            int(sum(f["latency"]["alert_misses"] for f in fold_evals if f["latency"]["alert_misses"] is not None))
            if any(f["latency"]["alert_misses"] is not None for f in fold_evals)
            else None
        ),
        "inference_mean_ms": _mean_or_none([f["inference_ms"]["mean_ms"] for f in fold_evals]),
        "inference_p95_ms": _mean_or_none([f["inference_ms"]["p95_ms"] for f in fold_evals]),
    }


def evaluate_loso(
    scores_path: Path,
    labels_path: Path,
    events_path: Path,
    config_path: Path,
    threshold_override: float | None = None,
    tuning_yaml: Path | None = None,
) -> dict[str, Any]:
    """Run leave-one-scene-out evaluation on cached scores and segment labels."""
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    crowd_cfg = cfg.get("crowd", {})
    threshold = (
        float(threshold_override)
        if threshold_override is not None
        else float(crowd_cfg.get("eval_threshold", 0.5))
    )
    min_confidence = float(cfg.get("fusion", {}).get("min_confidence", 0.3))
    alerts_cfg = cfg["alerts"]
    truncated_clips = [str(c) for c in crowd_cfg.get("eval_truncated_clips", [])]

    fold_tuning_map: dict[str, dict[str, float]] = {}
    if tuning_yaml is not None:
        with tuning_yaml.open("r", encoding="utf-8") as fh:
            tune_data = yaml.safe_load(fh) or {}
        for f in tune_data.get("folds", []):
            fold_tuning_map[str(f["held_out_scene"])] = {
                k: float(v) for k, v in dict(f["best_params"]).items()
            }

    score_rows = load_csv_dicts(scores_path)
    label_rows = load_csv_dicts(labels_path)
    joined = join_scores_and_labels(score_rows, label_rows)
    events = load_events_csv(events_path)
    events_by_clip = {str(ev["clip_path"]): ev for ev in events}

    splits = leave_one_scene_out_splits(joined)
    if len(splits) < 2:
        raise ValueError(f"Need at least 2 scenes for leave-one-scene-out evaluation, found {len(splits)}")

    folds: list[dict[str, Any]] = []
    det_evals: list[dict[str, Any]] = []
    base_evals: list[dict[str, Any]] = []
    all_clip_latencies: list[dict[str, Any]] = []

    for held_out_scene, tune_rows, test_rows in splits:
        fold_thresh = threshold
        eval_test_rows = test_rows
        if held_out_scene in fold_tuning_map:
            tuned_params = fold_tuning_map[held_out_scene]
            tuned_cfg = {**crowd_cfg, **tuned_params}
            rescored = rescore_rows_with_config(test_rows, tuned_cfg)
            eval_test_rows = [{**r, "score": s} for r, s in zip(test_rows, rescored)]
            if threshold_override is None and "eval_threshold" in tuned_params:
                fold_thresh = float(tuned_params["eval_threshold"])

        det_eval = evaluate_predictions(
            eval_test_rows,
            events_by_clip=events_by_clip,
            threshold=fold_thresh,
            min_confidence=min_confidence,
            alerts_cfg=alerts_cfg,
            score_key="score",
            apply_confidence_gate=True,
            truncated_clips=truncated_clips,
        )

        speed_thresh = select_best_speed_threshold(tune_rows, events_by_clip)
        base_eval = evaluate_predictions(
            test_rows,
            events_by_clip=events_by_clip,
            threshold=speed_thresh,
            min_confidence=0.0,
            alerts_cfg=None,
            score_key="baseline_speed",
            apply_confidence_gate=False,
            truncated_clips=truncated_clips,
        )

        det_evals.append(det_eval)
        base_evals.append(base_eval)
        all_clip_latencies.extend(det_eval["latency"]["per_clip"])
        folds.append(
            {
                "held_out_scene": held_out_scene,
                "threshold_used": fold_thresh,
                "tune_segments": len(tune_rows),
                "test_segments": len(test_rows),
                "baseline_speed_threshold": speed_thresh,
                "crowd_detector": det_eval,
                "speed_baseline": base_eval,
            }
        )

    def _agg_lat(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        seg_vals = [float(x["segment_latency_s"]) for x in items if x["segment_latency_s"] is not None]
        seg_misses = sum(1 for x in items if x["segment_miss"])
        alt_vals = [float(x["alert_latency_s"]) for x in items if x["alert_latency_s"] is not None]
        alt_misses = sum(1 for x in items if x["alert_miss"])
        return {
            "total_events": len(items),
            "segment_mean_latency_s": float(np.mean(seg_vals)) if seg_vals else None,
            "segment_misses": seg_misses,
            "alert_mean_latency_s": float(np.mean(alt_vals)) if alt_vals else None,
            "alert_misses": alt_misses,
        }

    non_trunc = [c for c in all_clip_latencies if not c["truncated"]]
    trunc_only = [c for c in all_clip_latencies if c["truncated"]]
    _ = compute_clip_latencies  # keep imported for direct consumers

    return {
        "protocol": "leave_one_scene_out",
        "threshold": threshold,
        "tuning_yaml": str(tuning_yaml) if tuning_yaml is not None else None,
        "min_confidence": min_confidence,
        "truncated_clips": truncated_clips,
        "num_folds": len(folds),
        "folds": folds,
        "mean_test_metrics": {
            "crowd_detector": _summarize_fold_means(det_evals),
            "speed_baseline": _summarize_fold_means(base_evals),
        },
        "pooled_latency": {
            "with_truncated": _agg_lat(all_clip_latencies),
            "without_truncated": _agg_lat(non_trunc),
            "truncated_clips_detail": trunc_only,
        },
    }


def format_summary_table(report: Mapping[str, Any]) -> str:
    """Format a readable plain-text summary table of LOSO results."""
    header_title = (
        f"Leave-one-scene-out evaluation (folds={report['num_folds']}, "
        f"threshold={report['threshold']}, min_confidence={report['min_confidence']})"
    )
    header_cols = (
        f"{'Fold / Model':<28} {'Norm F1':>8} {'Abn P':>8} {'Abn R':>8} {'Abn F1':>8} "
        f"{'FA/hr':>8} {'Lat(s)':>8} {'Excl':>6}"
    )
    lines = [
        header_title,
        "-" * 96,
        header_cols,
        "-" * 96,
    ]
    for fold in report["folds"]:
        scene = fold["held_out_scene"]
        for label, key in ((f"{scene} [CrowdDetector]", "crowd_detector"), (f"{scene} [SpeedBase]", "speed_baseline")):
            m = fold[key]
            no_alert = m["low_conf_as_no_alert"]
            lat = m["latency"]["segment_mean_latency_s"]
            lat_s = f"{lat:.2f}" if lat is not None else "miss"
            excl = m["exclude_low_conf"]["excluded_count"]
            lines.append(
                f"{label:<28} "
                f"{no_alert['normal']['f1']:>8.3f} "
                f"{no_alert['abnormal']['precision']:>8.3f} "
                f"{no_alert['abnormal']['recall']:>8.3f} "
                f"{no_alert['abnormal']['f1']:>8.3f} "
                f"{m['false_alarms_per_hour']:>8.2f} "
                f"{lat_s:>8} "
                f"{excl:>6}"
            )
    lines.append("-" * 96)
    for label, key in (("MEAN TEST [CrowdDetector]", "crowd_detector"), ("MEAN TEST [SpeedBase]", "speed_baseline")):
        mm = report["mean_test_metrics"][key]
        na = mm["low_conf_as_no_alert"]
        lat = mm["segment_mean_latency_s"]
        lat_s = f"{lat:.2f}" if lat is not None else "miss"
        lines.append(
            f"{label:<28} "
            f"{na['normal_f1']:>8.3f} "
            f"{na['abnormal_precision']:>8.3f} "
            f"{na['abnormal_recall']:>8.3f} "
            f"{na['abnormal_f1']:>8.3f} "
            f"{mm['false_alarms_per_hour']:>8.2f} "
            f"{lat_s:>8} "
            f"{mm['exclude_low_conf']['excluded_count_total']:>6}"
        )

    pooled = report.get("pooled_latency", {})
    with_t = pooled.get("with_truncated", {})
    without_t = pooled.get("without_truncated", {})
    if with_t:
        w_alt = with_t.get("alert_mean_latency_s")
        wo_alt = without_t.get("alert_mean_latency_s")
        w_seg = with_t.get("segment_mean_latency_s")
        wo_seg = without_t.get("segment_mean_latency_s")
        lines.append(
            f"Pooled latency (with truncated, n={with_t.get('total_events')}): "
            f"seg={f'{w_seg:.2f}s' if w_seg is not None else 'miss'} (misses={with_t.get('segment_misses')}), "
            f"alert={f'{w_alt:.2f}s' if w_alt is not None else 'miss'} (misses={with_t.get('alert_misses')})"
        )
        lines.append(
            f"Pooled latency (excl. truncated, n={without_t.get('total_events')}): "
            f"seg={f'{wo_seg:.2f}s' if wo_seg is not None else 'miss'} (misses={without_t.get('segment_misses')}), "
            f"alert={f'{wo_alt:.2f}s' if wo_alt is not None else 'miss'} (misses={without_t.get('alert_misses')})"
        )
        for tc in pooled.get("truncated_clips_detail", []):
            tc_alt = tc.get("alert_latency_s")
            lines.append(
                f"  Truncated clip {Path(tc['clip_path']).name}: "
                f"alert_lat={f'{tc_alt:.2f}s' if tc_alt is not None else 'miss'} "
                f"({tc.get('note')})"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True, help="Cached scores CSV from score_crowd_dataset.py")
    parser.add_argument("--labels", type=Path, required=True, help="Segment labels CSV from make_segment_labels.py")
    parser.add_argument(
        "--events",
        type=Path,
        default=Path("data/labels/umn_events.csv"),
        help="Clip events CSV (default: data/labels/umn_events.csv)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Config YAML path (default: configs/default.yaml)",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Score threshold override")
    parser.add_argument(
        "--tuning-yaml",
        type=Path,
        default=None,
        help="Optional crowd_tuning_suggestion.yaml to evaluate per-fold tuned parameters on held-out scenes",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("outputs/results/crowd_eval.json"),
        help="Output JSON report path (default: outputs/results/crowd_eval.json)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run LOSO evaluation, print table, and write JSON report."""
    args = build_parser().parse_args(argv)
    report = evaluate_loso(
        scores_path=args.scores,
        labels_path=args.labels,
        events_path=args.events,
        config_path=args.config,
        threshold_override=args.threshold,
        tuning_yaml=args.tuning_yaml,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(format_summary_table(report))
    print(f"saved={args.out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

