#!/usr/bin/env python3
"""Out-of-fold multi-scenario evaluation and publication chart generator.

Evaluates all trained CV fold checkpoints strictly on each fold's validation
split (zero data leakage) across Normal, Abuse, Assault, Fighting, and
RoadAccidents scenarios, and optionally generates Markdown tables + figures.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from threat_detection.alerts.temporal import PersistenceAlerter
from threat_detection.data.splits import validate_splits
from threat_detection.evaluation.cv_runner import binary_roc_auc, classification_metrics
from threat_detection.evaluation.metrics import false_alarms_per_hour
from threat_detection.features.extract import FEATURE_DIM
from threat_detection.models.classifier import CLASS_NAMES, CLASS_TO_IDX, build_threat_mlp, predict_proba
from threat_detection.models.mil import build_mil_mlp, score_bag


def _load_fold_models(fold_id: int, cv_dir: Path, device: str) -> tuple[Any, Any, float]:
    """Load MIL model, classifier model, and calibrated val threshold for one fold."""
    import torch

    mil_path = cv_dir / f"mil_fold_{fold_id}.pt"
    clf_path = cv_dir / f"clf_fold_{fold_id}.pt"
    meta_path = cv_dir / f"fold_{fold_id}_meta.json"
    if not (mil_path.exists() and clf_path.exists() and meta_path.exists()):
        raise FileNotFoundError(f"Missing fold {fold_id} artifacts in {cv_dir}")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    val_threshold = float(meta["val_threshold"])

    mil_model = build_mil_mlp().to(device)
    mil_model.load_state_dict(torch.load(mil_path, map_location=device))
    mil_model.eval()

    clf_model = build_threat_mlp().to(device)
    clf_model.load_state_dict(torch.load(clf_path, map_location=device))
    clf_model.eval()
    return mil_model, clf_model, val_threshold


def evaluate_out_of_fold_scenarios(
    splits_path: Path = Path("data/splits/ucf_cv_splits.json"),
    feature_dir: Path = Path("threat_outputs/features"),
    cv_dir: Path = Path("threat_outputs/cv_run"),
    holdout_path: Path | None = Path("threat_outputs/cv_run/holdout_eval.json"),
    min_consecutive: int = 3,
    cooldown_seconds: float = 30.0,
    window_seconds: float = 3.0,
    device: str = "cpu",
) -> dict[str, Any]:
    """Run leak-free out-of-fold evaluation aggregated across all five UCF scenarios."""
    splits = json.loads(splits_path.read_text(encoding="utf-8"))
    validate_splits(splits)

    records: list[dict[str, Any]] = []
    by_class: dict[str, list[dict[str, Any]]] = defaultdict(list)
    confusion = np.zeros((len(CLASS_NAMES), len(CLASS_NAMES)), dtype=np.int64)
    y_bin_all: list[int] = []
    s_max_all: list[float] = []
    y_true_cls: list[int] = []
    y_pred_cls: list[int] = []

    for fold in splits["folds"]:
        fold_id = int(fold["fold"])
        mil_model, clf_model, val_threshold = _load_fold_models(fold_id, cv_dir, device)

        for rec in fold["val"]:
            vid = str(rec["video_id"])
            folder = str(rec["folder"])
            true_label = str(rec["label"])
            is_threat = bool(rec["is_threat"])
            npy_path = feature_dir / folder / f"{vid}.npy"
            if not npy_path.exists():
                raise FileNotFoundError(f"Missing cached feature file: {npy_path}")

            bag = np.load(npy_path).astype(np.float32, copy=False)
            if bag.ndim != 2 or bag.shape[1] != FEATURE_DIM or bag.shape[0] == 0:
                raise ValueError(f"Invalid feature shape {bag.shape} in {npy_path}")

            win_scores = score_bag(mil_model, bag, device=device)
            max_score = float(win_scores.max())
            mean_score = float(win_scores.mean())

            alerter = PersistenceAlerter(
                threshold=val_threshold,
                min_consecutive=min_consecutive,
                cooldown_seconds=cooldown_seconds,
            )
            n_alerts = 0
            for win_idx, sc in enumerate(win_scores):
                if alerter.update(float(sc), (win_idx + 1) * window_seconds):
                    n_alerts += 1

            k_eval = min(3, len(win_scores))
            top_idx = np.argsort(win_scores)[-k_eval:]
            probs = predict_proba(clf_model, bag[top_idx], device=device).mean(axis=0)
            pred_idx = int(np.argmax(probs))
            pred_label = CLASS_NAMES[pred_idx]
            true_idx = CLASS_TO_IDX[true_label]

            confusion[true_idx, pred_idx] += 1
            y_bin_all.append(1 if is_threat else 0)
            s_max_all.append(max_score)
            y_true_cls.append(true_idx)
            y_pred_cls.append(pred_idx)

            row = {
                "fold": fold_id,
                "video_id": vid,
                "folder": folder,
                "true_label": true_label,
                "pred_label": pred_label,
                "is_threat": is_threat,
                "n_windows": int(bag.shape[0]),
                "duration_s": round(float(bag.shape[0]) * window_seconds, 1),
                "max_mil_score": round(max_score, 4),
                "mean_mil_score": round(mean_score, 4),
                "fold_threshold": round(val_threshold, 4),
                "n_alerts": n_alerts,
                "alert_triggered": n_alerts > 0,
                "pred_confidence": round(float(probs[pred_idx]), 4),
            }
            records.append(row)
            by_class[true_label].append(row)

    scenarios: dict[str, Any] = {}
    for cname in CLASS_NAMES:
        items = by_class.get(cname, [])
        if not items:
            continue
        max_scores = [it["max_mil_score"] for it in items]
        total_wins = sum(it["n_windows"] for it in items)
        total_hours = (total_wins * window_seconds) / 3600.0
        alert_videos = sum(1 for it in items if it["alert_triggered"])
        total_alerts = sum(it["n_alerts"] for it in items)
        exact_matches = sum(1 for it in items if it["pred_label"] == cname)
        if cname == "Normal":
            any_threat_pred = sum(1 for it in items if it["pred_label"] != "Normal")
        else:
            any_threat_pred = sum(1 for it in items if it["pred_label"] != "Normal")
        pred_counts = Counter(it["pred_label"] for it in items)

        scenarios[cname] = {
            "n_videos": len(items),
            "total_windows": total_wins,
            "total_hours": round(total_hours, 4),
            "mean_max_score": round(float(np.mean(max_scores)), 4),
            "median_max_score": round(float(np.median(max_scores)), 4),
            "p95_max_score": round(float(np.percentile(max_scores, 95)), 4),
            "alert_videos": alert_videos,
            "video_alert_rate": round(alert_videos / len(items), 4),
            "total_alerts": total_alerts,
            "alerts_per_hour": round(false_alarms_per_hour([0.0] * total_alerts, [], total_hours), 4)
            if total_hours > 0
            else 0.0,
            "exact_class_recall": round(exact_matches / len(items), 4),
            "any_threat_pred_count": any_threat_pred,
            "any_threat_pred_rate": round(any_threat_pred / len(items), 4),
            "predicted_breakdown": {c: int(pred_counts.get(c, 0)) for c in CLASS_NAMES},
        }

    threat_items = [r for r in records if r["is_threat"]]
    normal_items = [r for r in records if not r["is_threat"]]
    cls_metrics = classification_metrics(y_true_cls, y_pred_cls) if y_true_cls else {}

    summary: dict[str, Any] = {
        "n_videos": len(records),
        "total_windows": int(sum(r["n_windows"] for r in records)),
        "pooled_roc_auc": round(binary_roc_auc(y_bin_all, s_max_all), 4)
        if len(set(y_bin_all)) == 2
        else None,
        "pooled_classification": cls_metrics,
        "threat_vs_normal": {
            "n_threat_videos": len(threat_items),
            "threat_classified_as_threat_rate": round(
                sum(1 for r in threat_items if r["pred_label"] != "Normal") / len(threat_items), 4
            )
            if threat_items
            else 0.0,
            "threat_alert_triggered_rate": round(
                sum(1 for r in threat_items if r["alert_triggered"]) / len(threat_items), 4
            )
            if threat_items
            else 0.0,
            "n_normal_videos": len(normal_items),
            "normal_classified_as_normal_rate": round(
                sum(1 for r in normal_items if r["pred_label"] == "Normal") / len(normal_items), 4
            )
            if normal_items
            else 0.0,
            "normal_alert_triggered_rate": round(
                sum(1 for r in normal_items if r["alert_triggered"]) / len(normal_items), 4
            )
            if normal_items
            else 0.0,
        },
        "class_names": list(CLASS_NAMES),
        "confusion_matrix": confusion.tolist(),
        "scenarios": scenarios,
    }

    cv_summary_path = cv_dir / "cv_summary.json"
    if cv_summary_path.exists():
        summary["cv_summary"] = json.loads(cv_summary_path.read_text(encoding="utf-8"))
    if holdout_path is not None and holdout_path.exists():
        summary["holdout"] = json.loads(holdout_path.read_text(encoding="utf-8"))
    return summary


def render_scenario_eval_markdown(report: dict[str, Any]) -> str:
    """Format multi-scenario out-of-fold evaluation into Markdown tables."""
    tvn = report["threat_vs_normal"]
    lines = [
        "# Multi-Scenario Threat Evaluation (Out-of-Fold, Leak-Free)",
        "",
        f"- **Evaluated Videos:** {report['n_videos']} ({report['total_windows']} x 3s windows)",
        f"- **Pooled Video-Level ROC-AUC (Threat vs. Normal):** `{report['pooled_roc_auc']}`",
        f"- **Pooled 5-Class Accuracy:** `{report['pooled_classification'].get('accuracy', 0.0):.4f}`",
        f"- **Pooled 5-Class Macro-F1:** `{report['pooled_classification'].get('macro_f1', 0.0):.4f}`",
        f"- **Any-Threat Recall (Threat classified != Normal):** `{tvn['threat_classified_as_threat_rate']:.4f}`",
        f"- **Temporal Alert Trigger Rate on Threat Videos:** `{tvn['threat_alert_triggered_rate']:.4f}`",
        f"- **Temporal Alert Rate on CV Normal Videos:** `{tvn['normal_alert_triggered_rate']:.4f}`",
        "",
        "## Scenario-Wise Breakdown",
        "",
        "| Scenario | Videos | Windows | Mean Peak MIL | Exact Recall | Threat-Pred Rate | Alert Videos | Alert Rate |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for cname in report["class_names"]:
        st = report["scenarios"].get(cname)
        if not st:
            continue
        lines.append(
            f"| {cname} | {st['n_videos']} | {st['total_windows']} | "
            f"`{st['mean_max_score']:.4f}` | `{st['exact_class_recall']:.4f}` | "
            f"`{st['any_threat_pred_rate']:.4f}` | {st['alert_videos']} | `{st['video_alert_rate']:.4f}` |"
        )

    lines.extend(["", "## 5-Class Confusion Matrix (Rows = True, Cols = Predicted)", ""])
    header = "| True \\\\ Pred | " + " | ".join(report["class_names"]) + " |"
    sep = "|---|" + "|".join(["---:"] * len(report["class_names"])) + "|"
    lines.extend([header, sep])
    for idx, cname in enumerate(report["class_names"]):
        row_vals = " | ".join(str(v) for v in report["confusion_matrix"][idx])
        lines.append(f"| **{cname}** | {row_vals} |")

    if "holdout" in report and "final_test_normal" in report["holdout"]:
        fn = report["holdout"]["final_test_normal"]
        lines.extend(
            [
                "",
                "## Frozen Holdout (`Testing_Normal_Videos_Anomaly`)",
                "",
                f"- **Videos:** {fn['n_videos']} ({fn['total_hours']:.4f} hours)",
                f"- **Threshold Used (Best Fold 4):** `{report['holdout'].get('threshold')}`",
                f"- **False Alerts:** {fn['false_alerts']}",
                f"- **False Alarms / Hour:** `{fn['false_alarms_per_hour']:.4f}`",
            ]
        )
    lines.append("")
    return "\n".join(lines)


def _draw_architecture_diagram(out_path: Path) -> None:
    """Render clean pipeline architecture diagram for the project report."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch

    fig, ax = plt.subplots(figsize=(11.5, 5.2), dpi=300)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    def box(x: float, y: float, w: float, h: float, title: str, sub: str, fc: str, ec: str) -> None:
        patch = FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.12,rounding_size=0.15",
            facecolor=fc,
            edgecolor=ec,
            linewidth=1.8,
        )
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h * 0.63, title, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#0F172A")
        ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.6, color="#334155")

    def arrow(x1: float, y1: float, x2: float, y2: float) -> None:
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#475569"},
        )

    ax.text(
        6.0,
        5.25,
        "Sentinel Vision: End-to-End Surveillance Threat Detection Architecture",
        ha="center",
        va="center",
        fontsize=12.5,
        fontweight="bold",
        color="#0F172A",
    )

    box(0.3, 2.25, 2.0, 1.15, "Video Ingestion", "CCTV / MP4 / Cached .npy\n3.0s Segments", "#E0F2FE", "#0284C7")
    box(2.85, 3.45, 2.35, 1.15, "Spatiotemporal Embedder", "R3D-18 Backbone (3x16f)\n512-d L2-Normalised", "#DCFCE7", "#16A34A")
    box(2.85, 1.05, 2.35, 1.15, "Auxiliary Detectors", "Crowd Optical Flow\n& Harassment Risk Rules", "#FEF9C3", "#CA8A04")
    box(5.75, 3.45, 2.55, 1.15, "MIL Scorer + 5-Class MLP", "Ranking Hinge Loss\nNormal/Abuse/Assault/Fight/Road", "#EDE9FE", "#7C3AED")
    box(5.75, 1.05, 2.55, 1.15, "Pipeline Fusion", "Score Normalization\n& Max/Weighted Fusion", "#FFE4E6", "#E11D48")
    box(8.85, 2.95, 2.8, 1.35, "Persistence Alerter", "Val-Calibrated Threshold\nK=3 Windows, 30s Cooldown", "#FFEDD5", "#EA580C")
    box(8.85, 0.85, 2.8, 1.35, "SQLite Store & Dashboard", "alerts.db Audit Trail\nStreamlit Live UI + CSV", "#F1F5F9", "#334155")

    arrow(2.35, 3.0, 2.8, 3.95)
    arrow(2.35, 2.6, 2.8, 1.65)
    arrow(5.25, 4.02, 5.7, 4.02)
    arrow(5.25, 1.62, 5.7, 1.62)
    arrow(7.02, 3.4, 7.02, 2.25)
    arrow(8.35, 3.95, 8.8, 3.7)
    arrow(8.35, 1.75, 8.8, 3.35)
    arrow(10.25, 2.9, 10.25, 2.25)

    ax.text(
        6.0,
        0.25,
        "Design Principle: Human-in-the-loop alerting aid only — no face recognition, no automated enforcement decisions.",
        ha="center",
        va="center",
        fontsize=8.2,
        style="italic",
        color="#475569",
    )
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def generate_report_figures(report: dict[str, Any], out_dir: Path) -> list[Path]:
    """Generate architecture, CV fold, per-class F1, and scenario confusion charts."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    arch_path = out_dir / "fig_architecture.png"
    _draw_architecture_diagram(arch_path)
    saved.append(arch_path)

    cv_summary = report.get("cv_summary")
    if isinstance(cv_summary, dict) and cv_summary.get("folds"):
        folds = cv_summary["folds"]
        f_ids = [f"Fold {f['fold']}" for f in folds]
        aucs = [float(f["val_roc_auc"]) for f in folds]
        accs = [float(f["val_classification"]["accuracy"]) for f in folds]
        f1s = [float(f["val_classification"]["macro_f1"]) for f in folds]
        fas = [float(f["val_false_alarms_per_hour"]) for f in folds]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.2, 4.3), dpi=300)
        x = np.arange(len(f_ids))
        w = 0.25
        ax1.bar(x - w, aucs, w, label=f"Val ROC-AUC (mean={cv_summary['mean_val_roc_auc']:.3f})", color="#2563EB")
        ax1.bar(x, accs, w, label=f"Val Accuracy (mean={cv_summary['mean_val_accuracy']:.3f})", color="#16A34A")
        ax1.bar(x + w, f1s, w, label=f"Val Macro-F1 (mean={cv_summary['mean_val_macro_f1']:.3f})", color="#D97706")
        ax1.set_xticks(x, f_ids)
        ax1.set_ylim(0, 1.24)
        ax1.set_ylabel("Score")
        ax1.set_title("5-Fold Cross-Validation Metrics (Leak-Free)")
        ax1.grid(axis="y", linestyle="--", alpha=0.35)
        ax1.legend(loc="upper right", fontsize=8)

        bars = ax2.bar(f_ids, fas, color="#DC2626", alpha=0.85, width=0.48)
        ax2.axhline(
            float(cv_summary["mean_val_false_alarms_per_hour"]),
            color="#0F172A",
            linestyle="--",
            linewidth=1.3,
            label=f"Mean CV FA/hr = {cv_summary['mean_val_false_alarms_per_hour']:.2f}",
        )
        for bar, val in zip(bars, fas, strict=True):
            ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"{val:.2f}", ha="center", fontsize=8)
        ax2.set_ylabel("False Alarms / Hour")
        ax2.set_ylim(0, max(fas) + 0.8)
        ax2.set_title("Validation Normal False-Alarm Rate per Fold")
        ax2.grid(axis="y", linestyle="--", alpha=0.35)
        ax2.legend(loc="upper right", fontsize=8)

        fig.tight_layout()
        cv_fig_path = out_dir / "fig_cv_folds.png"
        fig.savefig(cv_fig_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(cv_fig_path)

    per_class = report.get("pooled_classification", {}).get("per_class", {})
    if per_class:
        cnames = [c for c in report["class_names"] if c in per_class]
        prec = [per_class[c]["precision"] for c in cnames]
        rec = [per_class[c]["recall"] for c in cnames]
        f1 = [per_class[c]["f1"] for c in cnames]

        fig, ax = plt.subplots(figsize=(9.5, 4.4), dpi=300)
        x = np.arange(len(cnames))
        w = 0.25
        ax.bar(x - w, prec, w, label="Precision", color="#0284C7")
        ax.bar(x, rec, w, label="Recall", color="#16A34A")
        ax.bar(x + w, f1, w, label="F1-Score", color="#7C3AED")
        for offset, vals in [(-w, prec), (0.0, rec), (w, f1)]:
            for xi, val in zip(x, vals, strict=True):
                ax.text(xi + offset, val + 0.015, f"{val:.2f}", ha="center", fontsize=7.5)
        ax.set_xticks(x, [f"{c}\n(n={per_class[c]['support']})" for c in cnames])
        ax.set_ylim(0, 0.92)
        ax.set_ylabel("Metric Value")
        ax.set_title("Pooled 5-Fold Out-of-Fold Classification Metrics by Threat Scenario")
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(loc="upper right")
        fig.tight_layout()
        cls_fig_path = out_dir / "fig_per_class_f1.png"
        fig.savefig(cls_fig_path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        saved.append(cls_fig_path)

    cm = np.asarray(report["confusion_matrix"], dtype=np.int64)
    cnames = report["class_names"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.6), dpi=300)
    im = ax1.imshow(cm, cmap="Blues")
    ax1.set_xticks(np.arange(len(cnames)), cnames, rotation=25, ha="right", fontsize=8.5)
    ax1.set_yticks(np.arange(len(cnames)), cnames, fontsize=8.5)
    ax1.set_xlabel("Predicted Class")
    ax1.set_ylabel("True Scenario")
    ax1.set_title("Out-of-Fold 5x5 Confusion Matrix (N=450 Videos)")
    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax1.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "#0F172A",
                fontsize=9,
            )
    fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)

    sc_names = [c for c in cnames if c in report["scenarios"]]
    alert_rates = [100.0 * report["scenarios"][c]["video_alert_rate"] for c in sc_names]
    threat_rates = [100.0 * report["scenarios"][c]["any_threat_pred_rate"] for c in sc_names]
    x = np.arange(len(sc_names))
    w = 0.34
    b1 = ax2.bar(x - w / 2, threat_rates, w, label="Threat-Class Predicted (%)", color="#2563EB")
    b2 = ax2.bar(x + w / 2, alert_rates, w, label="Temporal Alert Triggered (%)", color="#EA580C")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", fontsize=7.5)
    ax2.set_xticks(x, sc_names, rotation=20, ha="right", fontsize=8.5)
    ax2.set_ylim(0, 120)
    ax2.set_ylabel("Percentage of Videos (%)")
    ax2.set_title("Scenario Detection & Temporal Alert Rates")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8)

    fig.tight_layout()
    scen_fig_path = out_dir / "fig_scenario_detection.png"
    fig.savefig(scen_fig_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    saved.append(scen_fig_path)
    return saved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=Path("data/splits/ucf_cv_splits.json"))
    parser.add_argument("--feature-dir", type=Path, default=Path("threat_outputs/features"))
    parser.add_argument("--cv-dir", type=Path, default=Path("threat_outputs/cv_run"))
    parser.add_argument("--holdout", type=Path, default=Path("threat_outputs/cv_run/holdout_eval.json"))
    parser.add_argument("--md-out", type=Path, default=Path("docs/results/scenario_eval.md"))
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--figures-dir", type=Path, default=Path("docs/figures"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    report = evaluate_out_of_fold_scenarios(
        splits_path=args.splits,
        feature_dir=args.feature_dir,
        cv_dir=args.cv_dir,
        holdout_path=args.holdout,
        device=args.device,
    )
    md = render_scenario_eval_markdown(report)
    args.md_out.parent.mkdir(parents=True, exist_ok=True)
    args.md_out.write_text(md, encoding="utf-8")
    print(f"Wrote {args.md_out}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Wrote {args.json_out}")

    if args.figures_dir is not None:
        figs = generate_report_figures(report, args.figures_dir)
        print(f"Generated {len(figs)} figures in {args.figures_dir}")

    for cname in report["class_names"]:
        st = report["scenarios"].get(cname)
        if st:
            print(
                f"  {cname:14s}: n={st['n_videos']:3d} | exact_rec={st['exact_class_recall']:.3f} | "
                f"threat_pred={st['any_threat_pred_rate']:.3f} | alert_rate={st['video_alert_rate']:.3f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
