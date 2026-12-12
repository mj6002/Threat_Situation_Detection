"""Per-fold threat classifier trained strictly on training-fold window embeddings.

Enforces AGENTS.md rules:
- Fitted inside each CV fold using only that fold's training videos (including top-k MIL window selection).
- Never trains on `Testing_Normal_Videos_Anomaly` or out-of-scope classes.
- `torch` is imported inside functions so CI stays light.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from threat_detection.data.splits import THREAT_FOLDERS
from threat_detection.features.extract import FEATURE_DIM
from threat_detection.models.mil import score_bag

CLASS_NAMES: tuple[str, ...] = ("Normal", *sorted(THREAT_FOLDERS))
CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}


@dataclass(frozen=True)
class ClassifierTrainConfig:
    """Hyperparameters for per-fold threat classification head."""

    feature_dim: int = FEATURE_DIM
    hidden_dim: int = 128
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-4
    epochs: int = 45
    batch_size: int = 64
    top_k_per_threat_bag: int = 5
    top_k_per_normal_bag: int = 5
    class_weighted: bool = True
    seed: int = 42


def select_training_windows(
    mil_model: Any,
    train_bags: Sequence[np.ndarray],
    train_folder_labels: Sequence[str],
    top_k_threat: int = 3,
    top_k_normal: int = 3,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Select training windows per fold using the fold's fitted MIL scorer (zero val/test leakage)."""
    if len(train_bags) != len(train_folder_labels):
        raise ValueError("train_bags and train_folder_labels must have equal length")

    xs: list[np.ndarray] = []
    ys: list[int] = []

    for bag, label in zip(train_bags, train_folder_labels):
        if label not in CLASS_TO_IDX:
            raise ValueError(f"Unsupported training label {label!r}; expected one of {CLASS_NAMES}")
        arr = np.asarray(bag, dtype=np.float32)
        scores = score_bag(mil_model, arr, device=device)
        k = top_k_normal if label == "Normal" else top_k_threat
        k = min(max(1, k), len(scores))
        # Highest MIL-scoring windows from threat bags; representative windows from normal bags
        top_idx = np.argsort(scores)[-k:]
        for idx in top_idx:
            xs.append(arr[int(idx)])
            ys.append(CLASS_TO_IDX[label])

    return np.stack(xs, axis=0).astype(np.float32), np.array(ys, dtype=np.int64)


def build_threat_mlp(feature_dim: int = FEATURE_DIM, hidden_dim: int = 128, dropout: float = 0.2):
    """Build 5-class threat classifier `(N, 512) -> (N, 5)` inside function scope."""
    import torch.nn as nn

    return nn.Sequential(
        nn.Linear(feature_dim, hidden_dim),
        nn.ReLU(),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, len(CLASS_NAMES)),
    )


def train_classifier_fold(
    x_train: np.ndarray,
    y_train: np.ndarray,
    config: ClassifierTrainConfig | None = None,
    device: str = "auto",
) -> tuple[Any, list[float]]:
    """Fit multi-class threat classifier strictly on one CV fold's training windows."""
    import torch
    import torch.nn as nn

    cfg = config or ClassifierTrainConfig()
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device

    x_t = torch.from_numpy(np.asarray(x_train, dtype=np.float32)).to(resolved_device)
    y_t = torch.from_numpy(np.asarray(y_train, dtype=np.int64)).to(resolved_device)

    model = build_threat_mlp(cfg.feature_dim, cfg.hidden_dim, cfg.dropout).to(resolved_device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if cfg.class_weighted:
        counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=len(CLASS_NAMES)).astype(np.float32)
        present = counts > 0
        raw_w = np.zeros_like(counts)
        raw_w[present] = len(y_train) / (float(present.sum()) * counts[present])
        if raw_w[present].mean() > 0:
            raw_w[present] /= raw_w[present].mean()
        weight_t = torch.from_numpy(raw_w).to(resolved_device)
        criterion = nn.CrossEntropyLoss(weight=weight_t)
    else:
        criterion = nn.CrossEntropyLoss()

    n_samples = len(x_train)
    losses: list[float] = []
    model.train()
    for _ in range(cfg.epochs):
        perm = rng.permutation(n_samples)
        epoch_loss = 0.0
        n_batches = 0
        for start in range(0, n_samples, cfg.batch_size):
            idx = torch.from_numpy(perm[start : start + cfg.batch_size]).to(resolved_device)
            optimizer.zero_grad()
            logits = model(x_t[idx])
            loss = criterion(logits, y_t[idx])
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu().item())
            n_batches += 1
        losses.append(epoch_loss / max(1, n_batches))

    model.eval()
    return model, losses


def predict_proba(model: Any, features: np.ndarray, device: str | None = None) -> np.ndarray:
    """Return softmax class probabilities of shape `(n_windows, 5)` matching `CLASS_NAMES`."""
    import torch

    if device is None:
        device = str(next(model.parameters()).device)
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(np.asarray(features, dtype=np.float32)).to(device)
        logits = model(x)
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()
    return np.atleast_2d(probs).astype(np.float32, copy=False)
