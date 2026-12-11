#!/usr/bin/env python3
"""Phase 3b: LR training, alert-threshold calibration, 6-model LOSO evaluation, and feature ablation."""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from threat_detection.detectors.crowd import CROWD_FEATURE_NAMES, calibrate_bias
from threat_detection.detectors.crowd_eval_utils import (
    compute_classification_metrics,
    compute_false_alarms_per_hour_by_clip,
    evaluate_predictions,
    join_scores_and_labels,
    leave_one_scene_out_splits,
    load_csv_dicts,
    load_events_csv,
    rescore_rows_with_config,
)

# Reuse existing grid tuner on tune_rows
sys.path.insert(0, str(_REPO_ROOT / "scripts"))
from eval_crowd import _summarize_fold_means, select_best_speed_threshold
from tune_crowd import tune_on_fold

C_GRID = (0.01, 0.1, 1.0, 10.0)


def _extract_matrix(rows: Sequence[Mapping[str, Any]], feature_names: Sequence[str]) -> np.ndarray:
    return np.asarray([[float(r[name]) for name in feature_names] for r in rows], dtype=np.float64)


def _select_best_threshold(
    rows: Sequence[Mapping[str, Any]],
    scores: Sequence[float],
    events_by_clip: Mapping[str, Mapping[str, Any]],
    min_confidence: float,
) -> tuple[float, float, float]:
    """Choose operating threshold ``t`` on ``rows`` maximizing abnormal F1 (tie-break: lower FA/hr)."""
    confs = [float(r.get("confidence", 1.0)) for r in rows]
    y_true = [int(r["label"]) for r in rows]
    uniq = sorted({float(s) for s in scores if 0.02 <= float(s) <= 0.98})
    if len(uniq) > 60:
        candidates = [float(v) for v in np.unique(np.quantile(uniq, np.linspace(0.05, 0.98, 60)))]
    elif uniq:
        candidates = uniq
    else:
        candidates = [0.5]

    best_t = candidates[0]
    best_obj = (-1.0, float("-inf"))
    best_f1 = 0.0
    best_fa = 0.0
    for t in candidates:
        y_pred = [1 if (s >= t and c >= min_confidence) else 0 for s, c in zip(scores, confs)]
        m = compute_classification_metrics(y_true, y_pred)
        f1 = float(m["abnormal"]["f1"])
        fa = compute_false_alarms_per_hour_by_clip(rows, y_pred, events_by_clip)
        obj = (f1, -fa)
        if obj > best_obj:
            best_obj = obj
            best_t = t
            best_f1 = f1
            best_fa = fa

    return float(best_t), best_f1, best_fa


def fit_lr_and_calibrate(
    tune_rows: Sequence[Mapping[str, Any]],
    events_by_clip: Mapping[str, Mapping[str, Any]],
    base_crowd_cfg: Mapping[str, Any],
    feature_names: Sequence[str],
    min_confidence: float,
    target_threshold: float,
) -> dict[str, Any]:
    """Fit ``LogisticRegression(class_weight='balanced')`` over ``C_GRID`` and calibrate to ``target_threshold``."""
    X_tune = _extract_matrix(tune_rows, feature_names)
    y_tune = np.asarray([int(r["label"]) for r in tune_rows], dtype=np.int32)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_tune)
    means = [float(m) for m in scaler.mean_]
    stds = [float(max(s, 1e-6)) for s in scaler.scale_]

    best_bundle: dict[str, Any] | None = None
    best_obj = (-1.0, float("-inf"))

    for c_val in C_GRID:
        clf = LogisticRegression(class_weight="balanced", C=c_val, max_iter=1000, random_state=42)
        clf.fit(X_scaled, y_tune)
        weights = [float(w) for w in clf.coef_[0]]
        raw_bias = float(clf.intercept_[0])

        uncal_model = {
            "enabled": True,
            "feature_names": list(feature_names),
            "means": means,
            "stds": stds,
            "weights": weights,
            "bias": raw_bias,
        }
        cand_cfg = {**base_crowd_cfg, "model": uncal_model}
        tune_scores = rescore_rows_with_config(tune_rows, cand_cfg)
        op_t, tune_f1, tune_fa = _select_best_threshold(tune_rows, tune_scores, events_by_clip, min_confidence)
        obj = (tune_f1, -tune_fa)
        if obj > best_obj:
            best_obj = obj
            cal_bias, shift = calibrate_bias(raw_bias, op_t, target_threshold=target_threshold)
            best_bundle = {
                "C": float(c_val),
                "operating_threshold_t": float(op_t),
                "bias_shift": float(shift),
                "tune_abnormal_f1": float(tune_f1),
                "tune_fa_per_hour": float(tune_fa),
                "uncalibrated_model": uncal_model,
                "calibrated_model": {
                    **uncal_model,
                    "bias": float(cal_bias),
                    "calibration_operating_threshold": float(op_t),
                    "calibration_target_threshold": float(target_threshold),
                    "calibration_shift": float(shift),
                },
            }

    assert best_bundle is not None
    return best_bundle


def select_best_feature_threshold(
    tune_rows: Sequence[Mapping[str, Any]],
    events_by_clip: Mapping[str, Mapping[str, Any]],
    feature_key: str,
) -> float:
    """Choose threshold on a single raw feature (speed or motion_energy) on ``tune_rows``."""
    vals = sorted({float(r[feature_key]) for r in tune_rows})
    if not vals:
        return 0.0
    candidates = [float(v) for v in np.unique(np.quantile(vals, np.linspace(0.0, 1.0, 50)))] if len(vals) > 50 else vals
    y_true = [int(r["label"]) for r in tune_rows]
    feat_vals = [float(r[feature_key]) for r in tune_rows]

    best_t = candidates[0]
    best_obj = (-1.0, float("-inf"))
    for cand in candidates:
        y_pred = [1 if v >= cand else 0 for v in feat_vals]
        m = compute_classification_metrics(y_true, y_pred)
        f1 = float(m["abnormal"]["f1"])
        fa = compute_false_alarms_per_hour_by_clip(tune_rows, y_pred, events_by_clip)
        obj = (f1, -fa)
        if obj > best_obj:
            best_obj = obj
            best_t = cand
    return float(best_t)


def _pooled_latency(per_clip_items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    def _agg(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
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

    non_trunc = [c for c in per_clip_items if not c["truncated"]]
    return {
        "with_truncated": _agg(per_clip_items),
        "without_truncated": _agg(non_trunc),
    }


def _evaluate_model_loso(
    splits: Sequence[tuple[str, list[dict[str, Any]], list[dict[str, Any]]]],
    events_by_clip: Mapping[str, Mapping[str, Any]],
    crowd_cfg: Mapping[str, Any],
    alerts_cfg: Mapping[str, Any],
    min_confidence: float,
    truncated_clips: Sequence[str],
    feature_names: Sequence[str],
) -> dict[str, Any]:
    """Run LOSO evaluation for LR (uncalibrated & calibrated) using ``feature_names``."""
    uncal_evals: list[dict[str, Any]] = []
    cal_evals: list[dict[str, Any]] = []
    uncal_clips: list[dict[str, Any]] = []
    cal_clips: list[dict[str, Any]] = []
    fold_details: list[dict[str, Any]] = []
    target_t = float(alerts_cfg["threshold"])

    for held_out, tune_rows, test_rows in splits:
        bundle = fit_lr_and_calibrate(
            tune_rows=tune_rows,
            events_by_clip=events_by_clip,
            base_crowd_cfg=crowd_cfg,
            feature_names=feature_names,
            min_confidence=min_confidence,
            target_threshold=target_t,
        )

        # Uncalibrated LR on held-out scene (at threshold 0.5)
        uncal_cfg = {**crowd_cfg, "model": bundle["uncalibrated_model"]}
        uncal_scores = rescore_rows_with_config(test_rows, uncal_cfg)
        uncal_rows = [{**r, "score": s} for r, s in zip(test_rows, uncal_scores)]
        uncal_eval = evaluate_predictions(
            uncal_rows,
            events_by_clip=events_by_clip,
            threshold=0.5,
            min_confidence=min_confidence,
            alerts_cfg=alerts_cfg,
            score_key="score",
            apply_confidence_gate=True,
            truncated_clips=truncated_clips,
        )

        # Calibrated LR on held-out scene (at alerts.threshold = 0.6)
        cal_cfg = {**crowd_cfg, "model": bundle["calibrated_model"]}
        cal_scores = rescore_rows_with_config(test_rows, cal_cfg)
        cal_rows = [{**r, "score": s} for r, s in zip(test_rows, cal_scores)]
        cal_eval = evaluate_predictions(
            cal_rows,
            events_by_clip=events_by_clip,
            threshold=target_t,
            min_confidence=min_confidence,
            alerts_cfg=alerts_cfg,
            score_key="score",
            apply_confidence_gate=True,
            truncated_clips=truncated_clips,
        )

        uncal_evals.append(uncal_eval)
        cal_evals.append(cal_eval)
        uncal_clips.extend(uncal_eval["latency"]["per_clip"])
        cal_clips.extend(cal_eval["latency"]["per_clip"])
        fold_details.append(
            {
                "held_out_scene": held_out,
                "C": bundle["C"],
                "operating_threshold_t": bundle["operating_threshold_t"],
                "bias_shift": bundle["bias_shift"],
                "lr_uncalibrated": uncal_eval,
                "lr_calibrated": cal_eval,
            }
        )

    return {
        "folds": fold_details,
        "lr_uncalibrated_mean": _summarize_fold_means(uncal_evals),
        "lr_uncalibrated_latency": _pooled_latency(uncal_clips),
        "lr_calibrated_mean": _summarize_fold_means(cal_evals),
        "lr_calibrated_latency": _pooled_latency(cal_clips),
    }


def run_v2_suite(
    scores_path: Path,
    labels_path: Path,
    events_path: Path,
    config_path: Path,
) -> dict[str, Any]:
    """Run all 6 LOSO comparisons, feature ablation, and Step 8 decision check."""
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    crowd_cfg = dict(cfg["crowd"])
    alerts_cfg = cfg["alerts"]
    min_confidence = float(cfg.get("fusion", {}).get("min_confidence", 0.3))
    truncated_clips = [str(c) for c in crowd_cfg.get("eval_truncated_clips", [])]
    prov_thresh = float(crowd_cfg.get("eval_threshold", 0.5))
    target_t = float(alerts_cfg["threshold"])

    joined = join_scores_and_labels(load_csv_dicts(scores_path), load_csv_dicts(labels_path))
    events_by_clip = {str(ev["clip_path"]): ev for ev in load_events_csv(events_path)}
    splits = leave_one_scene_out_splits(joined)

    # 1, 2, 5, 6: provisional, grid-tuned, speed baseline, motion-energy baseline
    prov_evals, grid_evals, spd_evals, eng_evals = [], [], [], []
    prov_clips, grid_clips, spd_clips, eng_clips = [], [], [], []
    fold_baselines = []

    for held_out, tune_rows, test_rows in splits:
        # Provisional
        pe = evaluate_predictions(
            test_rows, events_by_clip, prov_thresh, min_confidence, alerts_cfg, "score", True, truncated_clips
        )
        prov_evals.append(pe)
        prov_clips.extend(pe["latency"]["per_clip"])

        # Grid-tuned (v1)
        best_grid, _, _ = tune_on_fold(tune_rows, events_by_clip, crowd_cfg, min_confidence)
        grid_cfg = {**crowd_cfg, **best_grid}
        grid_scores = rescore_rows_with_config(test_rows, grid_cfg)
        grid_rows = [{**r, "score": s} for r, s in zip(test_rows, grid_scores)]
        ge = evaluate_predictions(
            grid_rows,
            events_by_clip,
            float(best_grid["eval_threshold"]),
            min_confidence,
            alerts_cfg,
            "score",
            True,
            truncated_clips,
        )
        grid_evals.append(ge)
        grid_clips.extend(ge["latency"]["per_clip"])

        # Speed-only baseline (binarised to 0/1 for PersistenceAlerter comparison)
        sp_t = select_best_speed_threshold(tune_rows, events_by_clip)
        sp_bin = [{**r, "bin_score": 1.0 if float(r["speed"]) >= sp_t else 0.0} for r in test_rows]
        se = evaluate_predictions(
            sp_bin, events_by_clip, 0.5, 0.0, alerts_cfg, "bin_score", False, truncated_clips
        )
        spd_evals.append(se)
        spd_clips.extend(se["latency"]["per_clip"])

        # Motion-energy-only baseline
        en_t = select_best_feature_threshold(tune_rows, events_by_clip, "motion_energy")
        en_bin = [{**r, "bin_score": 1.0 if float(r["motion_energy"]) >= en_t else 0.0} for r in test_rows]
        ee = evaluate_predictions(
            en_bin, events_by_clip, 0.5, 0.0, alerts_cfg, "bin_score", False, truncated_clips
        )
        eng_evals.append(ee)
        eng_clips.extend(ee["latency"]["per_clip"])

        fold_baselines.append(
            {
                "held_out_scene": held_out,
                "provisional": pe,
                "grid_tuned": ge,
                "speed_baseline": se,
                "speed_threshold": sp_t,
                "motion_energy_baseline": ee,
                "motion_energy_threshold": en_t,
            }
        )

    # 3 & 4: Full 6-feature LR (uncalibrated + calibrated)
    lr_full = _evaluate_model_loso(
        splits, events_by_clip, crowd_cfg, alerts_cfg, min_confidence, truncated_clips, CROWD_FEATURE_NAMES
    )

    # 7: Feature ablation (drop one feature at a time)
    ablation: list[dict[str, Any]] = []
    for dropped in CROWD_FEATURE_NAMES:
        subset = [f for f in CROWD_FEATURE_NAMES if f != dropped]
        sub_res = _evaluate_model_loso(
            splits, events_by_clip, crowd_cfg, alerts_cfg, min_confidence, truncated_clips, subset
        )
        ablation.append(
            {
                "dropped_feature": dropped,
                "mean_test": sub_res["lr_calibrated_mean"],
                "latency": sub_res["lr_calibrated_latency"],
            }
        )

    # Fit final calibrated model on all clips for config suggestion (ONLY applied if Step 8 passes)
    final_bundle = fit_lr_and_calibrate(
        joined, events_by_clip, crowd_cfg, CROWD_FEATURE_NAMES, min_confidence, target_t
    )

    # 8: Decision rule check
    lr_cal_abn_f1 = float(lr_full["lr_calibrated_mean"]["low_conf_as_no_alert"]["abnormal_f1"])
    lr_cal_abn_r = float(lr_full["lr_calibrated_mean"]["low_conf_as_no_alert"]["abnormal_recall"])
    lr_cal_fa = float(lr_full["lr_calibrated_mean"]["false_alarms_per_hour"])
    sp_abn_f1 = float(_summarize_fold_means(spd_evals)["low_conf_as_no_alert"]["abnormal_f1"])
    sp_fa = float(_summarize_fold_means(spd_evals)["false_alarms_per_hour"])

    cond_f1 = lr_cal_abn_f1 >= sp_abn_f1
    cond_fa_rec = (lr_cal_fa <= sp_fa / 10.0) and (lr_cal_abn_r >= 0.5)
    apply_to_config = cond_f1 or cond_fa_rec

    return {
        "models": {
            "provisional": {
                "mean_test": _summarize_fold_means(prov_evals),
                "latency": _pooled_latency(prov_clips),
                "folds": [{"held_out_scene": f["held_out_scene"], **f["provisional"]} for f in fold_baselines],
            },
            "grid_tuned": {
                "mean_test": _summarize_fold_means(grid_evals),
                "latency": _pooled_latency(grid_clips),
                "folds": [{"held_out_scene": f["held_out_scene"], **f["grid_tuned"]} for f in fold_baselines],
            },
            "lr_uncalibrated": {
                "mean_test": lr_full["lr_uncalibrated_mean"],
                "latency": lr_full["lr_uncalibrated_latency"],
                "folds": [
                    {
                        "held_out_scene": f["held_out_scene"],
                        "C": f["C"],
                        **f["lr_uncalibrated"],
                    }
                    for f in lr_full["folds"]
                ],
            },
            "lr_calibrated": {
                "mean_test": lr_full["lr_calibrated_mean"],
                "latency": lr_full["lr_calibrated_latency"],
                "folds": [
                    {
                        "held_out_scene": f["held_out_scene"],
                        "C": f["C"],
                        "operating_threshold_t": f["operating_threshold_t"],
                        "bias_shift": f["bias_shift"],
                        **f["lr_calibrated"],
                    }
                    for f in lr_full["folds"]
                ],
            },
            "speed_baseline": {
                "mean_test": _summarize_fold_means(spd_evals),
                "latency": _pooled_latency(spd_clips),
                "folds": [
                    {"held_out_scene": f["held_out_scene"], "threshold": f["speed_threshold"], **f["speed_baseline"]}
                    for f in fold_baselines
                ],
            },
            "motion_energy_baseline": {
                "mean_test": _summarize_fold_means(eng_evals),
                "latency": _pooled_latency(eng_clips),
                "folds": [
                    {
                        "held_out_scene": f["held_out_scene"],
                        "threshold": f["motion_energy_threshold"],
                        **f["motion_energy_baseline"],
                    }
                    for f in fold_baselines
                ],
            },
        },
        "ablation": ablation,
        "final_calibrated_model": final_bundle["calibrated_model"],
        "final_model_fit_info": {
            "C": final_bundle["C"],
            "operating_threshold_t": final_bundle["operating_threshold_t"],
            "bias_shift": final_bundle["bias_shift"],
        },
        "decision": {
            "lr_cal_abnormal_f1": lr_cal_abn_f1,
            "speed_baseline_abnormal_f1": sp_abn_f1,
            "cond_f1_beats_baseline": cond_f1,
            "lr_cal_fa_per_hour": lr_cal_fa,
            "speed_baseline_fa_per_hour": sp_fa,
            "lr_cal_recall": lr_cal_abn_r,
            "cond_fa_10x_lower_and_recall_ge_05": cond_fa_rec,
            "apply_to_config": apply_to_config,
        },
    }


def format_v2_summary(report: Mapping[str, Any]) -> str:
    """Format readable comparison and ablation tables."""
    header = (
        f"{'Model':<24} {'Abn P':>6} {'Abn R':>6} {'Abn F1':>7} {'FA/hr':>8} "
        f"{'SegLat(11/10)':>14} {'AltLat(11/10)':>14} {'AltMiss':>8}"
    )
    lines = [
        "=== 6-Model LOSO Mean Test Comparison ===",
        header,
        "-" * 96,
    ]
    for name in (
        "provisional",
        "grid_tuned",
        "lr_uncalibrated",
        "lr_calibrated",
        "speed_baseline",
        "motion_energy_baseline",
    ):
        blk = report["models"][name]
        na = blk["mean_test"]["low_conf_as_no_alert"]
        lw = blk["latency"]["with_truncated"]
        lwo = blk["latency"]["without_truncated"]
        sl_w = f"{lw['segment_mean_latency_s']:.2f}" if lw["segment_mean_latency_s"] is not None else "miss"
        sl_wo = f"{lwo['segment_mean_latency_s']:.2f}" if lwo["segment_mean_latency_s"] is not None else "miss"
        al_w = f"{lw['alert_mean_latency_s']:.2f}" if lw["alert_mean_latency_s"] is not None else "miss"
        al_wo = f"{lwo['alert_mean_latency_s']:.2f}" if lwo["alert_mean_latency_s"] is not None else "miss"
        lines.append(
            f"{name:<24} {na['abnormal_precision']:>6.3f} {na['abnormal_recall']:>6.3f} "
            f"{na['abnormal_f1']:>7.3f} {blk['mean_test']['false_alarms_per_hour']:>8.2f} "
            f"{(sl_w + '/' + sl_wo):>14} {(al_w + '/' + al_wo):>14} "
            f"{str(lw['alert_misses']) + '/' + str(lwo['alert_misses']):>8}"
        )

    lines.append("\n=== LR Calibrated Per-Fold Calibration & Test Metrics ===")
    for f in report["models"]["lr_calibrated"]["folds"]:
        na = f["low_conf_as_no_alert"]
        lines.append(
            f"  {f['held_out_scene']}: C={f['C']} | t={f['operating_threshold_t']:.3f} | "
            f"shift={f['bias_shift']:+.3f} | Abn P={na['abnormal']['precision']:.3f} "
            f"R={na['abnormal']['recall']:.3f} F1={na['abnormal']['f1']:.3f} | "
            f"FA/hr={f['false_alarms_per_hour']:.2f} | alert_misses={f['latency']['alert_misses']}"
        )

    lines.append("\n=== Feature Ablation (LR Calibrated Mean Test) ===")
    for ab in report["ablation"]:
        na = ab["mean_test"]["low_conf_as_no_alert"]
        lw = ab["latency"]["with_truncated"]
        lines.append(
            f"  drop {ab['dropped_feature']:<19}: Abn P={na['abnormal_precision']:.3f} "
            f"R={na['abnormal_recall']:.3f} F1={na['abnormal_f1']:.3f} | "
            f"FA/hr={ab['mean_test']['false_alarms_per_hour']:.2f} | alert_misses={lw['alert_misses']}/11"
        )

    d = report["decision"]
    lines.append(
        f"\n=== Decision Rule ===\n"
        f"  cond_f1 ({d['lr_cal_abnormal_f1']:.3f} >= {d['speed_baseline_abnormal_f1']:.3f}): {d['cond_f1_beats_baseline']}\n"
        f"  cond_fa_rec (FA/hr {d['lr_cal_fa_per_hour']:.2f} <= {d['speed_baseline_fa_per_hour']/10.0:.2f} "
        f"and R {d['lr_cal_recall']:.3f} >= 0.5): {d['cond_fa_10x_lower_and_recall_ge_05']}\n"
        f"  APPLY TO configs/default.yaml: {d['apply_to_config']}"
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--events", type=Path, default=Path("data/labels/umn_events.csv"))
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"))
    parser.add_argument("--out-json", type=Path, default=Path("outputs/results/crowd_v2_eval.json"))
    parser.add_argument("--out-yaml", type=Path, default=Path("outputs/results/crowd_v2_model.yaml"))
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run v2 suite, save JSON & YAML suggestion, and print tables."""
    args = build_parser().parse_args(argv)
    report = run_v2_suite(args.scores, args.labels, args.events, args.config)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    args.out_yaml.parent.mkdir(parents=True, exist_ok=True)
    args.out_yaml.write_text(
        yaml.safe_dump({"crowd_model": report["final_calibrated_model"], **report["final_model_fit_info"]}, sort_keys=False),
        encoding="utf-8",
    )
    print(format_v2_summary(report))
    print(f"saved_json={args.out_json} | saved_yaml={args.out_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

