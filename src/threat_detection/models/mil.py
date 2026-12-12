"""Weakly-supervised Multiple Instance Learning (MIL) anomaly scorer (Sultani et al. style).

Enforces AGENTS.md rules:
- Scores are rankings in [0, 1], not calibrated probabilities.
- Thresholds are calibrated exclusively from validation normals inside a CV fold.
- Never trains on `Testing_Normal_Videos_Anomaly` or out-of-scope stress classes.
- `torch` is imported inside functions so CI stays light.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from threat_detection.data.splits import FINAL_TEST_NORMAL_FOLDERS, OOS_STRESS_FOLDERS
from threat_detection.features.extract import FEATURE_DIM
from threat_detection.types import Detector, DetectorOutput, Segment


@dataclass(frozen=True)
class MILTrainConfig:
    """Hyperparameters for per-fold MIL ranking training."""

    feature_dim: int = FEATURE_DIM
    hidden_dims: tuple[int, int] = (256, 64)
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 60
    batch_pairs: int = 32
    smoothness_weight: float = 8e-5
    sparsity_weight: float = 8e-5
    seed: int = 42


def calibrate_normal_threshold(val_normal_scores: Sequence[np.ndarray], quantile: float = 0.95) -> float:
    """Calibrate an alert threshold strictly from a fold's validation normal window scores."""
    if not 0.0 < quantile < 1.0:
        raise ValueError(f"quantile must be in (0, 1), got {quantile}")
    if not val_normal_scores:
        raise ValueError("val_normal_scores cannot be empty")
    all_scores = np.concatenate([np.asarray(s, dtype=np.float32).ravel() for s in val_normal_scores])
    if all_scores.size == 0:
        raise ValueError("val_normal_scores contained no window scores")
    return float(np.quantile(all_scores, quantile))


def load_bag_features(
    records: Sequence[dict[str, Any]],
    feature_dir: Path,
    for_training: bool = False,
) -> tuple[list[np.ndarray], list[int]]:
    """Load cached `(n_windows, 512)` feature bags for a split's records."""
    forbidden = FINAL_TEST_NORMAL_FOLDERS | OOS_STRESS_FOLDERS
    bags: list[np.ndarray] = []
    labels: list[int] = []

    for rec in records:
        folder = str(rec["folder"])
        video_id = str(rec["video_id"])
        if for_training and folder in forbidden:
            raise ValueError(f"Leakage violation: cannot load {folder}/{video_id} for training")
        npy_path = feature_dir / folder / f"{video_id}.npy"
        if not npy_path.exists():
            raise FileNotFoundError(f"Missing cached feature file: {npy_path}")
        arr = np.load(npy_path).astype(np.float32, copy=False)
        if arr.ndim != 2 or arr.shape[1] != FEATURE_DIM or arr.shape[0] == 0:
            raise ValueError(f"Invalid feature shape {arr.shape} in {npy_path}")
        bags.append(arr)
        labels.append(1 if bool(rec["is_threat"]) else 0)
    return bags, labels


def build_mil_mlp(feature_dim: int = FEATURE_DIM, hidden_dims: tuple[int, int] = (256, 64), dropout: float = 0.2):
    """Build the MIL window scoring MLP (`(N, D) -> (N,)`) inside function scope."""
    import torch.nn as nn

    h1, h2 = hidden_dims
    return nn.Sequential(
        nn.Linear(feature_dim, h1),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(h1, h2),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(h2, 1),
        nn.Sigmoid(),
    )


def mil_ranking_loss(
    pos_scores: Any,
    neg_scores: Any,
    smoothness_weight: float = 8e-5,
    sparsity_weight: float = 8e-5,
) -> Any:
    """Sultani et al. MIL hinge ranking loss + temporal smoothness + sparsity."""
    import torch

    hinge = torch.clamp(1.0 - pos_scores.max() + neg_scores.max(), min=0.0)
    smooth = torch.tensor(0.0, device=pos_scores.device)
    if pos_scores.numel() > 1:
        smooth = torch.mean((pos_scores[1:] - pos_scores[:-1]) ** 2)
    sparsity = torch.mean(pos_scores) + torch.mean(neg_scores)
    return hinge + smoothness_weight * smooth + sparsity_weight * sparsity


def train_mil_fold(
    train_bags: Sequence[np.ndarray],
    train_labels: Sequence[int],
    config: MILTrainConfig | None = None,
    device: str = "auto",
) -> tuple[Any, list[float]]:
    """Fit a MIL scorer strictly on one CV fold's training bags (`1`=threat, `0`=normal)."""
    import torch

    cfg = config or MILTrainConfig()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device

    pos_bags = [
        torch.from_numpy(np.asarray(b, dtype=np.float32)).to(resolved_device)
        for b, y in zip(train_bags, train_labels)
        if y == 1
    ]
    neg_bags = [
        torch.from_numpy(np.asarray(b, dtype=np.float32)).to(resolved_device)
        for b, y in zip(train_bags, train_labels)
        if y == 0
    ]
    if not pos_bags or not neg_bags:
        raise ValueError("Training fold requires both threat (1) and normal (0) bags")

    model = build_mil_mlp(cfg.feature_dim, cfg.hidden_dims, cfg.dropout).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    epoch_losses: list[float] = []
    model.train()
    for _ in range(cfg.epochs):
        total_loss = 0.0
        for _ in range(cfg.batch_pairs):
            pos = pos_bags[int(rng.integers(0, len(pos_bags)))]
            neg = neg_bags[int(rng.integers(0, len(neg_bags)))]
            optimizer.zero_grad()
            pos_s = model(pos).squeeze(-1)
            neg_s = model(neg).squeeze(-1)
            loss = mil_ranking_loss(pos_s, neg_s, cfg.smoothness_weight, cfg.sparsity_weight)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach().cpu().item())
        epoch_losses.append(total_loss / cfg.batch_pairs)

    model.eval()
    return model, epoch_losses


def score_bag(model: Any, features: np.ndarray, device: str | None = None) -> np.ndarray:
    """Return uncalibrated per-window MIL ranking scores in [0, 1] for `(n_windows, 512)`."""
    import torch

    if device is None:
        device = str(next(model.parameters()).device)
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(np.asarray(features, dtype=np.float32)).to(device)
        scores = model(x).squeeze(-1).detach().cpu().numpy()
    return np.atleast_1d(scores).astype(np.float32, copy=False)


class MILAnomalyDetector(Detector):
    """Adapter exposing a trained MIL scorer through the stable `Detector` contract."""

    name = "anomaly_mil"

    def __init__(
        self,
        model: Any,
        embed_segment_fn: Any | None = None,
        confidence: float = 1.0,
    ) -> None:
        self.model = model
        self.embed_segment_fn = embed_segment_fn
        self.confidence = confidence

    def predict(self, segment: Segment) -> DetectorOutput:
        """Score a `Segment` (expects precomputed 512-d vector in `segment.poses` or `embed_segment_fn`)."""
        if self.embed_segment_fn is not None:
            feat = np.asarray(self.embed_segment_fn(segment), dtype=np.float32).reshape(1, FEATURE_DIM)
        elif segment.poses is not None:
            feat = np.asarray(segment.poses, dtype=np.float32).reshape(1, FEATURE_DIM)
        else:
            raise ValueError("MILAnomalyDetector requires `embed_segment_fn` or a 512-d vector in `segment.poses`")

        scores = score_bag(self.model, feat)
        raw_score = float(np.clip(scores[0], 0.0, 1.0))
        return DetectorOutput(
            name=self.name,
            score=raw_score,
            confidence=self.confidence,
            meta={"kind": "mil_ranking_score"},
        )
