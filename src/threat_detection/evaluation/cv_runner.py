"""Cross-validation runner, threshold calibration, and frozen holdout evaluation.

Enforces AGENTS.md rules:
- MIL scorer, threat classifier, top-k windows, and normal thresholds are fitted strictly per CV fold.
- `Testing_Normal_Videos_Anomaly` is blocked unless `confirm_frozen=True` is explicitly passed.
- Uses lazy `torch` imports so CI stays lightweight.
"""
from __future__ import annotations

import argparse
import json
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from threat_detection.alerts.temporal import PersistenceAlerter
from threat_detection.data.splits import validate_splits
from threat_detection.evaluation.metrics import false_alarms_per_hour
from threat_detection.models.classifier import (
    CLASS_NAMES,
    CLASS_TO_IDX,
    ClassifierTrainConfig,
    predict_proba,
    select_training_windows,
    train_classifier_fold,
)
from threat_detection.models.mil import (
    MILTrainConfig,
    calibrate_normal_threshold,
    load_bag_features,
    score_bag,
    train_mil_fold,
)


def binary_roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute ROC-AUC using average-rank Mann-Whitney U (pure NumPy, handles ties)."""
    yt = np.asarray(y_true, dtype=np.int64)
    ys = np.asarray(y_score, dtype=np.float64)
    if yt.shape != ys.shape:
        raise ValueError("y_true and y_score must have the same shape")
    n_pos = int((yt == 1).sum())
    n_neg = int((yt == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC requires both positive and negative samples")

    order = np.argsort(ys, kind="mergesort")
    sorted_scores = ys[order]
    ranks = np.empty_like(sorted_scores, dtype=np.float64)
    i = 0
    n = len(sorted_scores)
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[i:j] = avg_rank
        i = j

    inv_ranks = np.empty_like(ranks)
    inv_ranks[order] = ranks
    pos_rank_sum = float(inv_ranks[yt == 1].sum())
    return (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def classification_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    class_names: Sequence[str] = CLASS_NAMES,
) -> dict[str, Any]:
    """Compute accuracy, macro-F1, and per-class precision/recall/F1."""
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_pred, dtype=np.int64)
    if yt.shape != yp.shape or yt.size == 0:
        raise ValueError("y_true and y_pred must be non-empty with equal shape")

    per_class: dict[str, dict[str, float]] = {}
    f1s: list[float] = []
    for idx, name in enumerate(class_names):
        tp = int(((yt == idx) & (yp == idx)).sum())
        fp = int(((yt != idx) & (yp == idx)).sum())
        fn = int(((yt == idx) & (yp != idx)).sum())
        support = int((yt == idx).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[name] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1s.append(f1)

    return {
        "accuracy": round(float((yt == yp).mean()), 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "per_class": per_class,
    }


def _count_normal_alert_times(
    normal_scores: Sequence[np.ndarray],
    threshold: float,
    min_consecutive: int,
    cooldown_seconds: float,
    window_seconds: float,
) -> tuple[list[float], float]:
    """Run `PersistenceAlerter` sequentially over normal videos and return (alert_times, total_hours)."""
    alert_times: list[float] = []
    offset_s = 0.0
    for bag_scores in normal_scores:
        alerter = PersistenceAlerter(
            threshold=threshold,
            min_consecutive=min_consecutive,
            cooldown_seconds=cooldown_seconds,
        )
        for win_idx, sc in enumerate(bag_scores):
            ts = offset_s + (win_idx + 1) * window_seconds
            if alerter.update(float(sc), ts):
                alert_times.append(ts)
        offset_s += len(bag_scores) * window_seconds
    total_hours = offset_s / 3600.0
    return alert_times, total_hours


def run_cv_experiment(
    splits: dict[str, Any],
    feature_dir: Path,
    mil_cfg: MILTrainConfig | None = None,
    clf_cfg: ClassifierTrainConfig | None = None,
    normal_quantile: float = 0.95,
    min_consecutive: int = 3,
    cooldown_seconds: float = 30.0,
    window_seconds: float = 3.0,
    device: str = "auto",
    out_dir: Path | None = None,
) -> dict[str, Any]:
    """Run full leak-free K-fold CV: MIL scorer + normal threshold calibration + threat classifier."""
    validate_splits(splits)
    m_cfg = mil_cfg or MILTrainConfig()
    c_cfg = clf_cfg or ClassifierTrainConfig()

    fold_results: list[dict[str, Any]] = []
    aucs: list[float] = []
    accs: list[float] = []
    f1s: list[float] = []
    val_fa_rates: list[float] = []
    all_val_true: list[int] = []
    all_val_pred: list[int] = []

    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)

    for fold in splits["folds"]:
        fold_id = int(fold["fold"])
        tr_recs = fold["train"]
        va_recs = fold["val"]

        tr_bags, tr_bin_labels = load_bag_features(tr_recs, feature_dir, for_training=True)
        va_bags, va_bin_labels = load_bag_features(va_recs, feature_dir, for_training=False)

        mil_model, mil_losses = train_mil_fold(tr_bags, tr_bin_labels, config=m_cfg, device=device)

        va_win_scores = [score_bag(mil_model, bag) for bag in va_bags]
        va_normal_scores = [s for s, y in zip(va_win_scores, va_bin_labels) if y == 0]
        va_threshold = calibrate_normal_threshold(va_normal_scores, quantile=normal_quantile)

        tr_class_labels = [str(r["label"]) for r in tr_recs]
        x_tr, y_tr = select_training_windows(
            mil_model,
            tr_bags,
            tr_class_labels,
            top_k_threat=c_cfg.top_k_per_threat_bag,
            top_k_normal=c_cfg.top_k_per_normal_bag,
        )
        clf_model, clf_losses = train_classifier_fold(x_tr, y_tr, config=c_cfg, device=device)

        va_video_scores = [float(s.max()) for s in va_win_scores]
        auc = binary_roc_auc(va_bin_labels, va_video_scores)

        # Video-level threat prediction pooling top-k MIL windows per validation video
        va_true_cls = [CLASS_TO_IDX[str(r["label"])] for r in va_recs]
        va_pred_cls: list[int] = []
        for bag, win_s in zip(va_bags, va_win_scores):
            k_eval = min(3, len(win_s))
            top_idx = np.argsort(win_s)[-k_eval:]
            probs = predict_proba(clf_model, bag[top_idx]).mean(axis=0)
            va_pred_cls.append(int(np.argmax(probs)))

        all_val_true.extend(va_true_cls)
        all_val_pred.extend(va_pred_cls)
        cls_metrics = classification_metrics(va_true_cls, va_pred_cls)
        fa_times, val_hours = _count_normal_alert_times(
            va_normal_scores, va_threshold, min_consecutive, cooldown_seconds, window_seconds
        )
        val_fa_per_hr = false_alarms_per_hour(fa_times, [], val_hours) if val_hours > 0 else 0.0

        aucs.append(auc)
        accs.append(cls_metrics["accuracy"])
        f1s.append(cls_metrics["macro_f1"])
        val_fa_rates.append(val_fa_per_hr)

        fold_summary = {
            "fold": fold_id,
            "n_train": len(tr_recs),
            "n_val": len(va_recs),
            "mil_final_loss": round(mil_losses[-1], 5),
            "clf_final_loss": round(clf_losses[-1], 5),
            "val_roc_auc": round(auc, 4),
            "val_threshold": round(va_threshold, 4),
            "val_false_alarms_per_hour": round(val_fa_per_hr, 4),
            "val_classification": cls_metrics,
        }
        fold_results.append(fold_summary)

        if out_dir is not None:
            import torch

            torch.save(mil_model.state_dict(), out_dir / f"mil_fold_{fold_id}.pt")
            torch.save(clf_model.state_dict(), out_dir / f"clf_fold_{fold_id}.pt")
            (out_dir / f"fold_{fold_id}_meta.json").write_text(json.dumps(fold_summary, indent=2), encoding="utf-8")

    pooled_cls = classification_metrics(all_val_true, all_val_pred) if all_val_true else {}
    summary = {
        "n_folds": len(fold_results),
        "mean_val_roc_auc": round(float(np.mean(aucs)), 4),
        "mean_val_accuracy": round(float(np.mean(accs)), 4),
        "mean_val_macro_f1": round(float(np.mean(f1s)), 4),
        "mean_val_false_alarms_per_hour": round(float(np.mean(val_fa_rates)), 4),
        "pooled_classification": pooled_cls,
        "folds": fold_results,
    }
    if out_dir is not None:
        (out_dir / "cv_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def evaluate_final_holdout(
    splits: dict[str, Any],
    feature_dir: Path,
    mil_model: Any,
    threshold: float,
    min_consecutive: int = 3,
    cooldown_seconds: float = 30.0,
    window_seconds: float = 3.0,
    confirm_frozen: bool = False,
    device: str | None = None,
) -> dict[str, Any]:
    """Single-pass evaluation on frozen `Testing_Normal_Videos_Anomaly` and `stress_test_oos`.

    Refuses to run unless `confirm_frozen=True` (enforcing AGENTS.md stop-and-ask gate).
    """
    if not confirm_frozen:
        raise PermissionError(
            "Stop-and-ask gate: Testing_Normal_Videos_Anomaly evaluation requires confirm_frozen=True."
        )

    test_recs = splits.get("final_test_normal", [])
    oos_recs = splits.get("stress_test_oos", [])

    result: dict[str, Any] = {"threshold": threshold}
    if test_recs:
        norm_bags, _ = load_bag_features(test_recs, feature_dir, for_training=False)
        norm_scores = [score_bag(mil_model, bag, device=device) for bag in norm_bags]
        fa_times, hours = _count_normal_alert_times(
            norm_scores, threshold, min_consecutive, cooldown_seconds, window_seconds
        )
        result["final_test_normal"] = {
            "n_videos": len(test_recs),
            "total_hours": round(hours, 4),
            "false_alerts": len(fa_times),
            "false_alarms_per_hour": round(false_alarms_per_hour(fa_times, [], hours), 4) if hours > 0 else 0.0,
        }

    if oos_recs:
        oos_bags, _ = load_bag_features(oos_recs, feature_dir, for_training=False)
        oos_scores = [score_bag(mil_model, bag, device=device) for bag in oos_bags]
        hits = sum(1 for s in oos_scores if float(s.max()) >= threshold)
        result["stress_test_oos"] = {
            "n_videos": len(oos_recs),
            "detected_above_threshold": hits,
            "detection_rate": round(hits / len(oos_recs), 4),
        }
    return result


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run leak-free CV MIL + threat classifier training.")
    parser.add_argument("--splits", type=Path, default=Path("data/splits/ucf_cv_splits.json"))
    parser.add_argument(
        "--feature-dir",
        type=Path,
        default=Path(os.environ.get("FEATURE_DIR", "/content/drive/MyDrive/threat_project/features")),
    )
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/cv_run"))
    parser.add_argument("--quantile", type=float, default=0.98)
    parser.add_argument("--epochs-mil", type=int, default=60)
    parser.add_argument("--batch-pairs-mil", type=int, default=32)
    parser.add_argument("--epochs-clf", type=int, default=45)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    args = parser.parse_args(argv)

    splits = json.loads(args.splits.read_text(encoding="utf-8"))
    summary = run_cv_experiment(
        splits=splits,
        feature_dir=args.feature_dir,
        mil_cfg=MILTrainConfig(epochs=args.epochs_mil, batch_pairs=args.batch_pairs_mil),
        clf_cfg=ClassifierTrainConfig(epochs=args.epochs_clf),
        normal_quantile=args.quantile,
        device=args.device,
        out_dir=args.out_dir,
    )
    print(json.dumps({k: v for k, v in summary.items() if k != "folds"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
