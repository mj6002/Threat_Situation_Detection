import pytest

from threat_detection.data.splits import VideoRecord, build_cv_splits, scene_group_key, validate_splits


def _make_records():
    recs = []
    for folder, label, is_threat, n in [
        ("Abuse", "Abuse", True, 10),
        ("Assault", "Assault", True, 10),
        ("Fighting", "Fighting", True, 10),
        ("RoadAccidents", "RoadAccidents", True, 10),
        ("Training_Normal_Videos_Anomaly", "Normal", False, 20),
        ("Testing_Normal_Videos_Anomaly", "Normal", False, 8),
        ("Robbery", "Robbery", True, 4),
    ]:
        for i in range(n):
            vid = f"{folder}_{i:03d}"
            recs.append(
                VideoRecord(
                    video_id=vid,
                    folder=folder,
                    label=label,
                    is_threat=is_threat,
                    group_key=scene_group_key(folder, vid),
                )
            )
    return recs


def test_build_cv_splits_isolates_testing_normal_and_oos():
    splits = build_cv_splits(_make_records(), n_folds=5, seed=42)
    validate_splits(splits)

    assert splits["summary"]["final_test_normal_count"] == 8
    assert splits["summary"]["stress_test_oos_by_folder"] == {"Robbery": 4}
    assert splits["summary"]["cv_total"] == 60

    all_val = [r["video_id"] for fold in splits["folds"] for r in fold["val"]]
    assert len(all_val) == 60
    assert len(set(all_val)) == 60


def test_group_leakage_keeps_clips_together():
    recs = [
        VideoRecord("Abuse001_part1", "Abuse", "Abuse", True, scene_group_key("Abuse", "Abuse001_part1")),
        VideoRecord("Abuse001_part2", "Abuse", "Abuse", True, scene_group_key("Abuse", "Abuse001_part2")),
        VideoRecord("Abuse002", "Abuse", "Abuse", True, scene_group_key("Abuse", "Abuse002")),
        VideoRecord(
            "Normal_001",
            "Training_Normal_Videos_Anomaly",
            "Normal",
            False,
            "Training_Normal_Videos_Anomaly/Normal_001",
        ),
        VideoRecord(
            "Normal_002",
            "Training_Normal_Videos_Anomaly",
            "Normal",
            False,
            "Training_Normal_Videos_Anomaly/Normal_002",
        ),
    ]
    splits = build_cv_splits(recs, n_folds=2, seed=42)
    validate_splits(splits)
    for fold in splits["folds"]:
        val_ids = {r["video_id"] for r in fold["val"]}
        if "Abuse001_part1" in val_ids or "Abuse001_part2" in val_ids:
            assert {"Abuse001_part1", "Abuse001_part2"}.issubset(val_ids)


def test_validate_splits_catches_testing_normal_leakage():
    splits = build_cv_splits(_make_records(), n_folds=3, seed=42)
    splits["folds"][0]["train"].append(
        {
            "video_id": "Normal_Test_001",
            "folder": "Testing_Normal_Videos_Anomaly",
            "label": "Normal",
            "is_threat": False,
        }
    )
    with pytest.raises(ValueError, match="Leakage violation"):
        validate_splits(splits)
