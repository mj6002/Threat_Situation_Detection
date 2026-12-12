"""Violence / threat detector adapter backed by the trained UCF-Crime MIL + classifier bundle."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from threat_detection.types import Detector, DetectorOutput, Segment


class ViolenceDetector(Detector):
    """Lazy-loading `Detector` wrapper around `UCFThreatDetector.from_bundle`."""

    name = "violence"

    def __init__(
        self,
        bundle_path: str | Path = "models/ucf_bundle.pt",
        device: str = "auto",
    ) -> None:
        self.bundle_path = Path(bundle_path)
        self.device = device
        self._delegate: Any = None

    def _get_delegate(self) -> Any:
        if self._delegate is None:
            from threat_detection.models.ucf_detector import UCFThreatDetector

            if not self.bundle_path.exists():
                raise FileNotFoundError(
                    f"Trained UCF bundle not found at {self.bundle_path}. "
                    "Export models/ucf_bundle.pt from Colab/Kaggle first."
                )
            self._delegate = UCFThreatDetector.from_bundle(self.bundle_path, device=self.device)
        return self._delegate

    def predict(self, segment: Segment) -> DetectorOutput:
        """Score a `Segment` using the trained UCF MIL + threat classifier bundle."""
        return self._get_delegate().predict(segment)
