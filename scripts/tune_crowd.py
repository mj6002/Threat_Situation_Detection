#!/usr/bin/env python3
"""Leave-one-scene-out grid tuning for CrowdDetector using cached segment features."""
from __future__ import annotations

import argparse
import itertools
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
    compute_false_alarms_per_hour_by_clip,
    evaluate_predictions,
    join_scores_and_labels,
    leave_one_scene_out_splits,
    load_csv_dicts,
    load_events_csv,
    rescore_rows_with_config,
)

# 3 * 3 * 2 * 2 * 2 * 2 = 144 combinations (< 300).
# min_speed_px_s is omitted from the fast grid because changing it changes pixel-level flow masks.
DEFAULT_GRID: dict[str, list[float]] = {
    "eval_threshold": [0.4, 0.5, 0.6],
    "score_bias": [-3.5, -3.0, -2.5],
    "w_rise": [0.5, 0.8],
    "w_div": [1.5, 2.5],
    "w_ent": [0.5, 1.0],
    "w_abs": [1.5, 2.5],
}


def tune_on_fold(
    tune_rows: Sequence[Mapping[str, Any]],
    events_by_clip: Mapping[str, Mapping[str, Any]],
    base_crowd_cfg: Mapping[str, Any],
    min_confidence: float,
    grid: Mapping[str, Sequence[float]] = DEFAULT_GRID,
) -> tuple[dict[str, float], float, float]:
    """Find best parameter tuple on ``tune_rows`` maximizing abnormal F1 (tie-break: lower FA/hr)."""
    keys = list(grid.keys())
    combos = list(itertools.product(*(grid[k] for k in keys)))
    y_true = [int(r["label"]) for r in tune_rows]
    confs = [float(r.get("confidence", 1.0)) for r in tune_rows]

    best_params: dict[str, float] = {}
    best_obj = (-1.0, float("-inf"))
    best_f1 = 0.0
    best_fa = 0.0

    for vals in combos:
        params = {k: float(v) for k, v in zip(keys, vals)}
        cand_cfg = dict(base_crowd_cfg)
        cand_cfg.update(params)

        scores = rescore_rows_with_config(tune_rows, cand_cfg)
        thresh = params["eval_threshold"]
        y_pred = [1 if (s >= thresh and c >= min_confidence) else 0 for s, c in zip(scores, confs)]

        metrics = compute_classification_metrics(y_true, y_pred)
        ab_f1 = float(metrics["abnormal"]["f1"])
        fa_hr = compute_false_alarms_per_hour_by_clip(tune_rows, y_pred, events_by_clip)
        obj = (ab_f1, -fa_hr)
        if obj > best_obj:
            best_obj = obj
            best_params = params
            best_f1 = ab_f1
            best_fa = fa_hr

    return best_params, best_f1, best_fa


def run_loso_tuning(
    scores_path: Path,
    labels_path: Path,
    events_path: Path,
    config_path: Path,
    grid: Mapping[str, Sequence[float]] = DEFAULT_GRID,
) -> dict[str, Any]:
    """Run LOSO tuning, evaluate each fold's tuned model on its held-out scene, and compute median suggestion."""
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    base_crowd_cfg = cfg["crowd"]
    min_confidence = float(cfg.get("fusion", {}).get("min_confidence", 0.3))
    alerts_cfg = cfg["alerts"]

    joined = join_scores_and_labels(load_csv_dicts(scores_path), load_csv_dicts(labels_path))
    events_by_clip = {str(ev["clip_path"]): ev for ev in load_events_csv(events_path)}
    splits = leave_one_scene_out_splits(joined)
    if len(splits) < 2:
        raise ValueError(f"Need at least 2 scenes for LOSO tuning, found {len(splits)}")

    fold_results: list[dict[str, Any]] = []
    for held_out, tune_rows, test_rows in splits:
        best_params, tune_f1, tune_fa = tune_on_fold(
            tune_rows=tune_rows,
            events_by_clip=events_by_clip,
            base_crowd_cfg=base_crowd_cfg,
            min_confidence=min_confidence,
            grid=grid,
        )

        tuned_cfg = dict(base_crowd_cfg)
        tuned_cfg.update(best_params)
        test_scores = rescore_rows_with_config(test_rows, tuned_cfg)
        rescored_test_rows = [{**r, "score": s} for r, s in zip(test_rows, test_scores)]

        test_eval = evaluate_predictions(
            rescored_test_rows,
            events_by_clip=events_by_clip,
            threshold=best_params["eval_threshold"],
            min_confidence=min_confidence,
            alerts_cfg=alerts_cfg,
            score_key="score",
            apply_confidence_gate=True,
        )
        fold_results.append(
            {
                "held_out_scene": held_out,
                "best_params": best_params,
                "tune_abnormal_f1": tune_f1,
                "tune_false_alarms_per_hour": tune_fa,
                "test_abnormal_f1": test_eval["low_conf_as_no_alert"]["abnormal"]["f1"],
                "test_false_alarms_per_hour": test_eval["false_alarms_per_hour"],
            }
        )

    param_names = list(grid.keys())
    stability: dict[str, dict[str, float]] = {}
    suggested_crowd_params: dict[str, float] = {}
    for pname in param_names:
        vals = [float(f["best_params"][pname]) for f in fold_results]
        median_val = float(np.median(vals))
        suggested_crowd_params[pname] = median_val
        stability[pname] = {
            "median": median_val,
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
            "std": float(np.std(vals)),
        }

    return {
        "note": (
            "Suggested crowd parameters (median across LOSO folds). "
            "min_speed_px_s was kept fixed from configs/default.yaml so cached flow features stay valid. "
            "Review before copying into configs/default.yaml."
        ),
        "grid_combinations": int(np.prod([len(v) for v in grid.values()])),
        "suggested_crowd": suggested_crowd_params,
        "stability_across_folds": stability,
        "folds": fold_results,
        "mean_held_out_abnormal_f1": float(np.mean([f["test_abnormal_f1"] for f in fold_results])),
        "mean_held_out_false_alarms_per_hour": float(
            np.mean([f["test_false_alarms_per_hour"] for f in fold_results])
        ),
    }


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
    parser.add_argument(
        "--out-yaml",
        type=Path,
        default=Path("outputs/results/crowd_tuning_suggestion.yaml"),
        help="Output YAML suggestion path (default: outputs/results/crowd_tuning_suggestion.yaml)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run LOSO grid tuning and write YAML suggestion."""
    args = build_parser().parse_args(argv)
    result = run_loso_tuning(
        scores_path=args.scores,
        labels_path=args.labels,
        events_path=args.events,
        config_path=args.config,
    )
    args.out_yaml.parent.mkdir(parents=True, exist_ok=True)
    args.out_yaml.write_text(yaml.safe_dump(result, sort_keys=False), encoding="utf-8")

    print(f"combinations={result['grid_combinations']} | mean_test_abn_f1={result['mean_held_out_abnormal_f1']:.3f}")
    print(f"suggested_crowd={result['suggested_crowd']}")
    print(f"saved={args.out_yaml}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

