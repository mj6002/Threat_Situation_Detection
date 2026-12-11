"""Two-stage IoU multi-object tracker (ByteTrack-style) and track JSON exporter.

Produces `{track_id: [(timestamp, x1, y1, x2, y2), ...]}` compatible with
`RiskPatternDetector` and `app/runner.py:load_tracks_for_source`.
"""
from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from threat_detection.types import Segment


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix of shape `(len(boxes_a), len(boxes_b))`."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0:1].T, boxes_b[:, 1:2].T, boxes_b[:, 2:3].T, boxes_b[:, 3:4].T

    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)

    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = np.maximum(area_a + area_b - inter, 1e-6)
    return (inter / union).astype(np.float32)


def _match_iou(
    tracks_boxes: np.ndarray,
    det_boxes: np.ndarray,
    min_iou: float,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Optimal assignment via scipy Hungarian (with greedy fallback if scipy is absent)."""
    if len(tracks_boxes) == 0 or len(det_boxes) == 0:
        return [], list(range(len(tracks_boxes))), list(range(len(det_boxes)))

    iou = _iou_matrix(tracks_boxes, det_boxes)
    matched: list[tuple[int, int]] = []
    unmatched_t = set(range(len(tracks_boxes)))
    unmatched_d = set(range(len(det_boxes)))

    try:
        from scipy.optimize import linear_sum_assignment

        rows, cols = linear_sum_assignment(1.0 - iou)
        pairs = [(int(r), int(c)) for r, c in zip(rows, cols)]
    except ImportError:
        flat = np.argsort(-iou.ravel())
        pairs = []
        used_r: set[int] = set()
        used_c: set[int] = set()
        n_cols = iou.shape[1]
        for idx in flat:
            r, c = divmod(int(idx), n_cols)
            if r not in used_r and c not in used_c:
                pairs.append((r, c))
                used_r.add(r)
                used_c.add(c)

    for r, c in pairs:
        if float(iou[r, c]) >= min_iou:
            matched.append((r, c))
            unmatched_t.discard(r)
            unmatched_d.discard(c)
    return matched, sorted(unmatched_t), sorted(unmatched_d)


@dataclass
class _TrackState:
    track_id: int
    box: np.ndarray
    missed: int = 0


class ByteTrackTracker:
    """Two-stage high/low-confidence IoU tracker (ByteTrack association pattern)."""

    def __init__(
        self,
        high_thresh: float = 0.45,
        low_thresh: float = 0.15,
        match_iou_high: float = 0.30,
        match_iou_low: float = 0.25,
        max_lost: int = 10,
    ) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.match_iou_high = match_iou_high
        self.match_iou_low = match_iou_low
        self.max_lost = max_lost
        self._next_id = 1
        self._tracks: list[_TrackState] = []

    def reset(self) -> None:
        self._next_id = 1
        self._tracks = []

    def update(self, detections: Sequence[Sequence[float]]) -> list[tuple[int, tuple[float, float, float, float]]]:
        """Update tracks for one frame; returns `[(track_id, (x1, y1, x2, y2)), ...]`."""
        dets = np.asarray(detections, dtype=np.float32) if detections else np.zeros((0, 5), dtype=np.float32)
        if dets.ndim == 1 and dets.size == 0:
            dets = np.zeros((0, 5), dtype=np.float32)

        high_mask = dets[:, 4] >= self.high_thresh if len(dets) else np.zeros(0, dtype=bool)
        low_mask = (
            (dets[:, 4] >= self.low_thresh) & (~high_mask) if len(dets) else np.zeros(0, dtype=bool)
        )
        high_dets = dets[high_mask, :4]
        low_dets = dets[low_mask, :4]

        active_outputs: list[tuple[int, tuple[float, float, float, float]]] = []
        track_boxes = (
            np.stack([t.box for t in self._tracks], axis=0)
            if self._tracks
            else np.zeros((0, 4), dtype=np.float32)
        )

        # Stage 1: match active tracks against high-confidence detections
        m_high, un_t, un_d_high = _match_iou(track_boxes, high_dets, self.match_iou_high)
        matched_t_indices: set[int] = set()
        for t_idx, d_idx in m_high:
            trk = self._tracks[t_idx]
            trk.box = high_dets[d_idx]
            trk.missed = 0
            matched_t_indices.add(t_idx)
            active_outputs.append((trk.track_id, tuple(float(v) for v in trk.box)))

        # Stage 2: recover remaining tracks using low-confidence detections
        rem_tracks = [self._tracks[i] for i in un_t]
        rem_boxes = np.stack([t.box for t in rem_tracks], axis=0) if rem_tracks else np.zeros((0, 4), dtype=np.float32)
        m_low, un_t_low, _ = _match_iou(rem_boxes, low_dets, self.match_iou_low)
        for local_idx, d_idx in m_low:
            trk = rem_tracks[local_idx]
            trk.box = low_dets[d_idx]
            trk.missed = 0
            active_outputs.append((trk.track_id, tuple(float(v) for v in trk.box)))

        for local_idx in un_t_low:
            rem_tracks[local_idx].missed += 1

        # Spawn new tracks from unmatched high-confidence detections
        for d_idx in un_d_high:
            box = high_dets[d_idx]
            trk = _TrackState(track_id=self._next_id, box=box, missed=0)
            self._next_id += 1
            self._tracks.append(trk)
            active_outputs.append((trk.track_id, tuple(float(v) for v in box)))

        self._tracks = [t for t in self._tracks if t.missed <= self.max_lost]
        return active_outputs


def track_segment_people(
    segment: Segment,
    detector: Any,
    tracker: ByteTrackTracker | None = None,
) -> Segment:
    """Detect & associate people across `segment.frames`, populating `segment.tracks`."""
    trk = tracker or ByteTrackTracker()
    tracks: dict[int, list[tuple[float, float, float, float, float]]] = {}
    for ts, frame in zip(segment.timestamps, segment.frames):
        dets = detector.detect(frame)
        for tid, (x1, y1, x2, y2) in trk.update(dets):
            tracks.setdefault(tid, []).append((float(ts), x1, y1, x2, y2))
    segment.tracks = tracks
    return segment


def export_tracks_json(
    video_path: Path,
    out_path: Path,
    detector: Any,
    every_seconds: float = 0.5,
) -> Path:
    """Run person detection + ByteTrack across a video and write `data/processed/tracks/<stem>.json`."""
    from threat_detection.io.video import sample_frames

    tracker = ByteTrackTracker()
    tracks: dict[str, list[list[float]]] = {}
    for ts, frame in sample_frames(str(video_path), every_seconds=every_seconds):
        dets = detector.detect(frame)
        for tid, (x1, y1, x2, y2) in tracker.update(dets):
            tracks.setdefault(str(tid), []).append(
                [round(float(ts), 4), round(x1, 2), round(y1, 2), round(x2, 2), round(y2, 2)]
            )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"source": video_path.name, "tracks": tracks}, indent=2), encoding="utf-8")
    return out_path
