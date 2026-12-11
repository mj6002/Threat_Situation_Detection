"""Person detection (YOLOv8 primary, torchvision COCO person fallback).

Lazy-imports `torch`, `torchvision`, `ultralytics`, and `cv2` inside methods so CI tests stay light.
"""
from __future__ import annotations

from typing import Any

import numpy as np


class PersonDetector:
    """Detect people in BGR frames, returning `[x1, y1, x2, y2, confidence]` boxes."""

    def __init__(
        self,
        weights: str = "yolov8n.pt",
        conf: float = 0.4,
        backend: str = "auto",
        device: str = "auto",
        pretrained: bool = True,
    ) -> None:
        self.weights = weights
        self.conf = float(conf)
        self.backend = backend
        self.device = device
        self.pretrained = pretrained
        self._model: Any = None
        self._active_backend: str | None = None

    def _load_model(self) -> None:
        if self._model is not None:
            return
        if self.backend in ("auto", "ultralytics"):
            try:
                from ultralytics import YOLO  # type: ignore[import-not-found]

                self._model = YOLO(self.weights)
                self._active_backend = "ultralytics"
                return
            except ImportError:
                if self.backend == "ultralytics":
                    raise

        import torch
        from torchvision.models.detection import (
            SSDLite320_MobileNet_V3_Large_Weights,
            ssdlite320_mobilenet_v3_large,
        )

        resolved = ("cuda" if torch.cuda.is_available() else "cpu") if self.device == "auto" else self.device
        tv_weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT if self.pretrained else None
        backbone_weights = None if not self.pretrained else "DEFAULT"
        kwargs = {"weights": tv_weights}
        if backbone_weights is None:
            kwargs["weights_backbone"] = None
        model = ssdlite320_mobilenet_v3_large(**kwargs)
        model.eval()
        model.to(resolved)
        self._model = (model, resolved)
        self._active_backend = "torchvision"

    def detect(self, frame: Any) -> list[list[float]]:
        """Return person boxes for one BGR frame as `[x1, y1, x2, y2, confidence]`."""
        arr = np.asarray(frame)
        if arr.ndim != 3 or arr.size == 0:
            return []

        self._load_model()
        boxes_out: list[list[float]] = []

        if self._active_backend == "ultralytics":
            results = self._model.predict(arr, conf=self.conf, classes=[0], verbose=False)
            if results and results[0].boxes is not None:
                xyxy = results[0].boxes.xyxy.cpu().numpy()
                confs = results[0].boxes.conf.cpu().numpy()
                for box, score in zip(xyxy, confs):
                    if float(score) >= self.conf:
                        boxes_out.append([float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(score)])
            return boxes_out

        import cv2
        import torch

        model, resolved = self._model
        rgb = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(rgb).permute(2, 0, 1).float().div(255.0).to(resolved)
        with torch.no_grad():
            pred = model([tensor])[0]

        labels = pred["labels"].detach().cpu().numpy()
        scores = pred["scores"].detach().cpu().numpy()
        boxes = pred["boxes"].detach().cpu().numpy()
        # COCO label 1 == "person"
        for lbl, score, box in zip(labels, scores, boxes):
            if int(lbl) == 1 and float(score) >= self.conf:
                boxes_out.append([float(box[0]), float(box[1]), float(box[2]), float(box[3]), float(score)])
        return boxes_out
