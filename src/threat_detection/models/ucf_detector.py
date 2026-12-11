"""Detector adapter wiring MIL anomaly scorer + threat classifier into `ThreatPipeline`.

Keeps `types.py` stable and avoids modifying B's `detectors/violence.py` without approval.
"""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from threat_detection.features.extract import (
    FEATURE_DIM,
    INPUT_SIZE,
    build_r3d18_embedder,
    l2_normalize,
    sample_window_clips,
)
from threat_detection.models.classifier import CLASS_NAMES, build_threat_mlp, predict_proba
from threat_detection.models.mil import build_mil_mlp, score_bag
from threat_detection.types import Detector, DetectorOutput, Segment


def _embed_bgr_frames(
    frames: list[Any],
    embed_clips_fn: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Resize BGR frames to 112x112 RGB, sample 3x16-frame clips, and L2-normalise."""
    import cv2

    rgb_frames = [
        cv2.cvtColor(cv2.resize(frame, INPUT_SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        for frame in frames
    ]
    clips = sample_window_clips(rgb_frames)
    clip_embs = embed_clips_fn(clips)
    win_emb = clip_embs.mean(axis=0, keepdims=True)
    return l2_normalize(win_emb)


def save_ucf_bundle(
    out_path: Path,
    mil_model: Any,
    clf_model: Any,
    threshold: float,
) -> None:
    """Save trained MIL + classifier weights and calibrated normal threshold."""
    import torch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mil_state_dict": mil_model.state_dict(),
            "clf_state_dict": clf_model.state_dict(),
            "threshold": float(threshold),
            "class_names": list(CLASS_NAMES),
        },
        out_path,
    )


class UCFThreatDetector(Detector):
    """End-to-end `Detector` combining 512-d `r3d_18`, MIL scorer, and 5-class threat classifier."""

    name = "violence"

    def __init__(
        self,
        mil_model: Any,
        clf_model: Any,
        threshold: float = 0.5,
        embed_clips_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        device: str = "auto",
    ) -> None:
        self.mil_model = mil_model
        self.clf_model = clf_model
        self.threshold = float(threshold)
        self._embed_clips_fn = embed_clips_fn
        self._device = device

    @classmethod
    def from_bundle(cls, bundle_path: Path, device: str = "auto") -> UCFThreatDetector:
        """Load a saved MIL + classifier checkpoint bundle."""
        import torch

        resolved = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        ckpt = torch.load(bundle_path, map_location=resolved)
        mil_model = build_mil_mlp().to(resolved)
        mil_model.load_state_dict(ckpt["mil_state_dict"])
        mil_model.eval()

        clf_model = build_threat_mlp().to(resolved)
        clf_model.load_state_dict(ckpt["clf_state_dict"])
        clf_model.eval()
        return cls(mil_model=mil_model, clf_model=clf_model, threshold=float(ckpt["threshold"]), device=resolved)

    def _get_feature(self, segment: Segment) -> np.ndarray:
        if segment.poses is not None:
            arr = np.asarray(segment.poses, dtype=np.float32)
            if arr.shape == (FEATURE_DIM,) or arr.shape == (1, FEATURE_DIM):
                return l2_normalize(arr.reshape(1, FEATURE_DIM))
        if not segment.frames:
            raise ValueError("Segment must provide either `frames` or a 512-d vector in `segment.poses`")
        if self._embed_clips_fn is None:
            self._embed_clips_fn, _ = build_r3d18_embedder(device=self._device)
        return _embed_bgr_frames(segment.frames, self._embed_clips_fn)

    def predict(self, segment: Segment) -> DetectorOutput:
        feat = self._get_feature(segment)
        mil_score = float(np.clip(score_bag(self.mil_model, feat)[0], 0.0, 1.0))
        probs = predict_proba(self.clf_model, feat)[0]
        class_probs = {name: round(float(p), 4) for name, p in zip(CLASS_NAMES, probs)}
        pred_idx = int(np.argmax(probs))
        pred_class = CLASS_NAMES[pred_idx]
        threat_prob = float(np.clip(1.0 - class_probs["Normal"], 0.0, 1.0))
        # Combine MIL anomaly ranking with threat classifier confidence
        score = float(np.clip(0.5 * mil_score + 0.5 * threat_prob, 0.0, 1.0))
        confidence = float(np.clip(max(probs), 0.0, 1.0))

        return DetectorOutput(
            name=self.name,
            score=score,
            confidence=confidence,
            meta={
                "mil_score": round(mil_score, 4),
                "threshold": round(self.threshold, 4),
                "above_mil_threshold": mil_score >= self.threshold,
                "predicted_class": pred_class,
                "class_probs": class_probs,
            },
        )
