#!/usr/bin/env python3
"""Optional video-level proxy evaluation of CrowdDetector on Violent Flows."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from threat_detection.detectors.crowd import CrowdDetector
from threat_detection.detectors.crowd_eval_utils import compute_classification_metrics
from threat_detection.io.video import iter_segments


def aggregate_video_score(segment_scores: list[float], agg: str = "top3_mean") -> float:
    """Aggregate segment scores into a single video-level score (``max`` or ``top3_mean``)."""
    if not segment_scores:
        return 0.0
    if agg == "max":
        return float(max(segment_scores))
    if agg == "top3_mean":
        top3 = sorted(segment_scores, reverse=True)[:3]
        return float(np.mean(top3))
    raise ValueError(f"Unknown aggregation mode: {agg}")


def load_video_labels(labels_csv: Path, folds_csv: Path | None = None) -> list[dict[str, Any]]:
    """Load ``video_path,label`` rows and attach official folds from ``folds_csv`` if provided."""
    fold_map: dict[str, str] = {}
    if folds_csv is not None:
        with folds_csv.open("r", encoding="utf-8", newline="") as fh:
            for row in csv.DictReader(fh):
                vp = (row.get("video_path") or "").strip()
                fld = (row.get("fold") or "").strip()
                if vp and fld:
                    fold_map[vp] = fld

    rows: list[dict[str, Any]] = []
    with labels_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            vp = (row.get("video_path") or "").strip()
            if not vp or vp.startswith("#"):
                continue
            fold = (row.get("fold") or "").strip() or fold_map.get(vp, "all")
            rows.append({"video_path": vp, "label": int(row["label"]), "fold": fold})
    return rows


def evaluate_violent_flows(
    labels_csv: Path,
    config_path: Path,
    folds_csv: Path | None = None,
    agg: str = "top3_mean",
    threshold_override: float | None = None,
) -> dict[str, Any]:
    """Run CrowdDetector on Violent Flows clips as a proxy crowd-violence test."""
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    sampling_cfg = cfg["sampling"]
    every_seconds = float(sampling_cfg["every_seconds"])
    frames_per_segment = int(sampling_cfg["frames_per_segment"])
    crowd_cfg = cfg["crowd"]
    threshold = (
        float(threshold_override)
        if threshold_override is not None
        else float(crowd_cfg.get("eval_threshold", 0.5))
    )

    detector = CrowdDetector(crowd_cfg)
    items = load_video_labels(labels_csv, folds_csv=folds_csv)

    by_fold: dict[str, list[dict[str, Any]]] = defaultdict(list)
    seg_times_ms: list[float] = []

    for item in items:
        vp = Path(item["video_path"])
        resolved = vp if vp.exists() else _REPO_ROOT / vp
        detector.reset()
        seg_scores: list[float] = []
        for seg in iter_segments(str(resolved), every_seconds=every_seconds, frames_per_segment=frames_per_segment):
            t0 = time.perf_counter()
            out = detector.predict(seg)
            seg_times_ms.append((time.perf_counter() - t0) * 1000.0)
            seg_scores.append(out.score)

        v_score = aggregate_video_score(seg_scores, agg=agg)
        v_pred = 1 if v_score >= threshold else 0
        by_fold[item["fold"]].append(
            {
                "video_path": item["video_path"],
                "label": item["label"],
                "video_score": v_score,
                "pred": v_pred,
                "num_segments": len(seg_scores),
            }
        )

    fold_reports: dict[str, Any] = {}
    all_true: list[int] = []
    all_pred: list[int] = []
    for fold_name, fold_items in sorted(by_fold.items()):
        y_true = [x["label"] for x in fold_items]
        y_pred = [x["pred"] for x in fold_items]
        all_true.extend(y_true)
        all_pred.extend(y_pred)
        fold_reports[fold_name] = compute_classification_metrics(y_true, y_pred)

    return {
        "task": "violent_flows_proxy",
        "aggregation": agg,
        "threshold": threshold,
        "overall": compute_classification_metrics(all_true, all_pred),
        "by_fold": fold_reports,
        "inference_ms": {
            "mean_ms": float(np.mean(seg_times_ms)) if seg_times_ms else None,
            "p95_ms": float(np.percentile(seg_times_ms, 95)) if seg_times_ms else None,
        },
    }


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True, help="CSV with video_path,label[,fold]")
    parser.add_argument("--folds", type=Path, default=None, help="Optional official folds CSV (video_path,fold)")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Config YAML path (default: configs/default.yaml)",
    )
    parser.add_argument("--agg", choices=["max", "top3_mean"], default="top3_mean", help="Video score aggregation")
    parser.add_argument("--threshold", type=float, default=None, help="Score threshold override")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("outputs/results/violent_flows_eval.json"),
        help="Output JSON report path (default: outputs/results/violent_flows_eval.json)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run Violent Flows proxy evaluation and write JSON report."""
    args = build_parser().parse_args(argv)
    report = evaluate_violent_flows(
        labels_csv=args.labels,
        config_path=args.config,
        folds_csv=args.folds,
        agg=args.agg,
        threshold_override=args.threshold,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    overall_abn = report["overall"]["abnormal"]
    print(
        f"videos={report['overall']['count']} | abnormal_f1={overall_abn['f1']:.3f} | saved={args.out_json}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

