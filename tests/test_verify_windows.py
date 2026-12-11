from pathlib import Path

import pytest

from scripts.verify_road_accidents import append_verified_interval, load_verified_video_ids
from threat_detection.data.windows import load_verified_events_csv


def test_append_and_resume_verified_road_accidents(tmp_path):
    csv_path = tmp_path / "road_accidents_verified.csv"
    vid = Path("data/raw/ucf_crime/RoadAccidents/RoadAccidents021_x264.mp4")

    append_verified_interval(csv_path, vid, "RoadAccidents", 2.5, 9.0)
    done = load_verified_video_ids(csv_path)
    assert done == {"RoadAccidents021_x264"}

    events = load_verified_events_csv(csv_path)
    assert len(events) == 1
    assert events[0].start_s == 2.5 and events[0].end_s == 9.0

    with pytest.raises(ValueError, match="Invalid interval"):
        append_verified_interval(csv_path, vid, "RoadAccidents", 10.0, 5.0)
