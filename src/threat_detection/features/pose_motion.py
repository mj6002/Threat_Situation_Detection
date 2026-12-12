"""Pose keypoints and motion features per tracked person using MediaPipe Pose."""
from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np

from threat_detection.types import Segment


def _extract_crop_pose(crop_bgr: np.ndarray, pose_model: Any) -> list[tuple[float, float, float]] | None:
    """Run MediaPipe Pose on a BGR person crop and return normalised `(x, y, visibility)` landmarks."""
    import cv2

    if crop_bgr.size == 0 or crop_bgr.shape[0] < 8 or crop_bgr.shape[1] < 8:
        return None
    rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
    res = pose_model.process(rgb)
    if not res.pose_landmarks:
        return None
    return [(float(lm.x), float(lm.y), float(lm.visibility)) for lm in res.pose_landmarks.landmark]


def compute_track_motion_stats(
    tracks: dict[Any, list[tuple[float, float, float, float, float]]],
) -> dict[str, Any]:
    """Compute per-track centroid speeds (H/s) and minimum pairwise separation (in box heights H)."""
    speeds_h_s: dict[Any, float] = {}
    centers_by_time: dict[Any, list[tuple[float, float, float, float]]] = {}

    for tid, pts in tracks.items():
        if not pts:
            continue
        ordered = sorted(pts, key=lambda p: p[0])
        centers = [
            (float(t), 0.5 * (x1 + x2), 0.5 * (y1 + y2), max(float(y2 - y1), 1.0))
            for t, x1, y1, x2, y2 in ordered
        ]
        centers_by_time[tid] = centers
        step_speeds: list[float] = []
        for (t0, x0, y0, h0), (t1, x1, y1, h1) in itertools.pairwise(centers):
            dt = t1 - t0
            if dt > 1e-4:
                h_ref = 0.5 * (h0 + h1)
                dist = math.hypot(x1 - x0, y1 - y0) / h_ref
                step_speeds.append(dist / dt)
        speeds_h_s[tid] = float(np.mean(step_speeds)) if step_speeds else 0.0

    min_pair_dist_h: float | None = None
    tids = list(centers_by_time)
    for i, tid_a in enumerate(tids):
        for tid_b in tids[i + 1 :]:
            for ta, xa, ya, ha in centers_by_time[tid_a]:
                for tb, xb, yb, hb in centers_by_time[tid_b]:
                    if abs(ta - tb) <= 0.1:
                        dist_h = math.hypot(xa - xb, ya - yb) / (0.5 * (ha + hb))
                        if min_pair_dist_h is None or dist_h < min_pair_dist_h:
                            min_pair_dist_h = dist_h

    return {
        "speeds_h_s": speeds_h_s,
        "min_pair_dist_h": min_pair_dist_h,
    }


def extract_pose_motion(segment: Segment, min_detection_confidence: float = 0.5) -> Segment:
    """Set `segment.poses` with `{track_id: [(timestamp, keypoints), ...]}` and motion stats."""
    if not segment.tracks:
        segment.poses = {"keypoints": {}, "motion": {"speeds_h_s": {}, "min_pair_dist_h": None}}
        return segment

    keypoints_by_track: dict[Any, list[tuple[float, list[tuple[float, float, float]] | None]]] = {}
    motion = compute_track_motion_stats(segment.tracks)

    if segment.frames and segment.timestamps:
        try:
            import mediapipe as mp  # type: ignore[import-not-found]

            pose_ctx = mp.solutions.pose.Pose(
                static_image_mode=True,
                model_complexity=0,
                min_detection_confidence=min_detection_confidence,
            )
        except (ImportError, AttributeError, RuntimeError):
            pose_ctx = None

        if pose_ctx is not None:
            try:
                frame_pairs = list(zip(segment.timestamps, segment.frames))
                for tid, pts in segment.tracks.items():
                    for ts, x1, y1, x2, y2 in pts:
                        nearest_t, frame = min(frame_pairs, key=lambda fp: abs(fp[0] - ts))
                        if abs(nearest_t - ts) > 0.25:
                            continue
                        arr = np.asarray(frame)
                        h_img, w_img = arr.shape[:2]
                        ix1 = max(0, min(w_img - 1, int(x1)))
                        iy1 = max(0, min(h_img - 1, int(y1)))
                        ix2 = max(ix1 + 1, min(w_img, int(x2)))
                        iy2 = max(iy1 + 1, min(h_img, int(y2)))
                        kps = _extract_crop_pose(arr[iy1:iy2, ix1:ix2], pose_ctx)
                        keypoints_by_track.setdefault(tid, []).append((float(ts), kps))
            finally:
                pose_ctx.close()

    segment.poses = {"keypoints": keypoints_by_track, "motion": motion}
    return segment
