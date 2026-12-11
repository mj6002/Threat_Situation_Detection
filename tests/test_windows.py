import json

import pytest

from threat_detection.data.windows import (
    EventInterval,
    align_windows_to_events,
    load_verified_events_csv,
    overlap_fraction,
    parse_uca_annotations,
)


def test_load_verified_events_csv_skips_comments(tmp_path):
    csv_file = tmp_path / "events.csv"
    csv_file.write_text(
        "video_path,class,event_start_s,event_end_s,source\n"
        "# comment row\n"
        "data/raw/ucf_crime/Abuse/Abuse005_x264.mp4,Abuse,5.0,15.0,verified\n",
        encoding="utf-8",
    )
    events = load_verified_events_csv(csv_file)
    assert events == [EventInterval("Abuse", "Abuse005_x264", 5.0, 15.0, "verified")]


def test_load_verified_events_csv_rejects_bad_interval(tmp_path):
    csv_file = tmp_path / "bad.csv"
    csv_file.write_text(
        "video_path,class,event_start_s,event_end_s,source\n"
        "Abuse005_x264.mp4,Abuse,15.0,10.0,verified\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="invalid interval"):
        load_verified_events_csv(csv_file)


def test_parse_uca_and_align_windows(tmp_path):
    uca = tmp_path / "uca.json"
    uca.write_text(
        json.dumps(
            {
                "Abuse001_x264": {"timestamps": [[3.0, 8.5]]},
                "Robbery001_x264": {"timestamps": [[1.0, 4.0]]},
            }
        ),
        encoding="utf-8",
    )
    events = parse_uca_annotations(uca, allowed_folders=["Abuse"])
    assert len(events) == 1
    assert events[0].folder == "Abuse"

    windows = [[0.0, 3.0], [3.0, 6.0], [6.0, 9.0], [9.0, 12.0]]
    # [6.0, 9.0] overlaps [3.0, 8.5] by 2.5/3.0 = 0.833 >= 0.5
    assert overlap_fraction(6.0, 9.0, 3.0, 8.5) == pytest.approx(2.5 / 3.0)
    labels = align_windows_to_events(windows, events, min_overlap=0.5)
    assert labels == [0, 1, 1, 0]
