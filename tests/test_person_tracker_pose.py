import json

import numpy as np
import pytest

from threat_detection.features.pose_motion import compute_track_motion_stats, extract_pose_motion
from threat_detection.tracking.bytetrack import ByteTrackTracker, export_tracks_json, track_segment_people
from threat_detection.types import Segment


class _DummyPersonDetector:
    def __init__(self, per_frame_boxes):
        self._boxes = list(per_frame_boxes)
        self._i = 0

    def detect(self, frame):
        out = self._boxes[self._i] if self._i < len(self._boxes) else []
        self._i += 1
        return out


def test_bytetrack_tracker_recovers_low_conf_detection():
    trk = ByteTrackTracker(high_thresh=0.45, low_thresh=0.15, match_iou_high=0.3, match_iou_low=0.25)
    # Frame 0: high-confidence detection creates track ID 1
    out0 = trk.update([[10.0, 10.0, 50.0, 110.0, 0.9]])
    assert len(out0) == 1
    tid0 = out0[0][0]

    # Frame 1: detection confidence drops to 0.25 (still recovered by Stage 2, same ID)
    out1 = trk.update([[12.0, 10.0, 52.0, 110.0, 0.25]])
    assert len(out1) == 1
    assert out1[0][0] == tid0


def test_track_segment_people_and_pose_motion():
    det = _DummyPersonDetector(
        [
            [[10, 10, 50, 110, 0.9], [120, 10, 160, 110, 0.85]],
            [[20, 10, 60, 110, 0.88], [110, 10, 150, 110, 0.82]],
        ]
    )
    seg = Segment(frames=[np.zeros((120, 200, 3), dtype=np.uint8)] * 2, timestamps=[0.0, 0.5])
    track_segment_people(seg, det)
    assert seg.tracks is not None
    assert len(seg.tracks) == 2

    extract_pose_motion(seg)
    assert isinstance(seg.poses, dict)
    stats = compute_track_motion_stats(seg.tracks)
    assert len(stats["speeds_h_s"]) == 2
    assert stats["min_pair_dist_h"] is not None and stats["min_pair_dist_h"] < 1.2


def test_person_detector_torchvision_and_export_tracks(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    pytest.importorskip("cv2")
    import cv2

    from threat_detection.detection.person_detector import PersonDetector

    det = PersonDetector(conf=0.5, backend="torchvision", device="cpu", pretrained=False)
    boxes = det.detect(np.zeros((120, 160, 3), dtype=np.uint8))
    assert isinstance(boxes, list)

    clip = tmp_path / "sample.avi"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (160, 120))
    for _ in range(10):
        writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
    writer.release()

    out_json = tmp_path / "tracks" / "sample.json"
    export_tracks_json(clip, out_json, _DummyPersonDetector([[[10, 10, 40, 80, 0.9]]] * 5))
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["source"] == "sample.avi"
    assert "1" in payload["tracks"]
