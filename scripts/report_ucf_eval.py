#!/usr/bin/env python3
"""Render CV and frozen-holdout JSON metrics into a Markdown evaluation report."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def render_ucf_eval_markdown(
    cv_summary: dict[str, Any],
    holdout: dict[str, Any] | None = None,
) -> str:
    """Format `cv_summary.json` (and optional `holdout_eval.json`) into Markdown tables."""
    lines = [
        "# UCF-Crime MIL + Threat Classifier Evaluation",
        "",
        "Generated from leak-free K-fold cross-validation (`src/threat_detection/evaluation/cv_runner.py`).",
        "",
        "## 1. Cross-Validation Summary",
        "",
        f"- **Folds:** {cv_summary['n_folds']}",
        f"- **Mean Val ROC-AUC:** `{cv_summary['mean_val_roc_auc']:.4f}`",
        f"- **Mean Val Accuracy:** `{cv_summary['mean_val_accuracy']:.4f}`",
        f"- **Mean Val Macro-F1:** `{cv_summary['mean_val_macro_f1']:.4f}`",
        f"- **Mean Val False Alarms / Hour:** `{cv_summary['mean_val_false_alarms_per_hour']:.4f}`",
        "",
        "| Fold | Train | Val | Val ROC-AUC | Val Threshold | Val Accuracy | Val Macro-F1 | Val FA/hr |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for f in cv_summary.get("folds", []):
        cls_m = f["val_classification"]
        lines.append(
            f"| {f['fold']} | {f['n_train']} | {f['n_val']} | "
            f"`{f['val_roc_auc']:.4f}` | `{f['val_threshold']:.4f}` | "
            f"`{cls_m['accuracy']:.4f}` | `{cls_m['macro_f1']:.4f}` | "
            f"`{f['val_false_alarms_per_hour']:.4f}` |"
        )

    pooled = cv_summary.get("pooled_classification")
    if isinstance(pooled, dict) and "per_class" in pooled:
        lines.extend(
            [
                "",
                "### Per-Class Validation Metrics (Pooled Across Folds)",
                "",
                "| Class | Support | Precision | Recall | F1 |",
                "|---|---:|---:|---:|---:|",
            ]
        )
        for cname, stats in pooled["per_class"].items():
            lines.append(
                f"| {cname} | {stats['support']} | `{stats['precision']:.4f}` | "
                f"`{stats['recall']:.4f}` | `{stats['f1']:.4f}` |"
            )

    if holdout is not None:
        lines.extend(["", "## 2. Frozen Holdout Evaluation", ""])
        if "final_test_normal" in holdout:
            fn = holdout["final_test_normal"]
            lines.extend(
                [
                    f"- **`Testing_Normal_Videos_Anomaly` videos:** {fn['n_videos']}",
                    f"- **Total duration (hours):** `{fn['total_hours']:.4f}`",
                    f"- **False alerts:** {fn['false_alerts']}",
                    f"- **False alarms / hour:** `{fn['false_alarms_per_hour']:.4f}`",
                ]
            )
        if "stress_test_oos" in holdout:
            oos = holdout["stress_test_oos"]
            lines.extend(
                [
                    f"- **Out-of-scope stress videos:** {oos['n_videos']}",
                    f"- **Detected >= threshold:** {oos['detected_above_threshold']}",
                    f"- **OOS detection rate:** `{oos['detection_rate']:.4f}`",
                ]
            )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cv-summary", type=Path, required=True)
    parser.add_argument("--holdout", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("docs/results/ucf_mil_eval.md"))
    args = parser.parse_args(argv)

    cv_summary = json.loads(args.cv_summary.read_text(encoding="utf-8"))
    holdout = json.loads(args.holdout.read_text(encoding="utf-8")) if args.holdout and args.holdout.exists() else None
    md = render_ucf_eval_markdown(cv_summary, holdout=holdout)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(md, encoding="utf-8")
    print(f"Wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
