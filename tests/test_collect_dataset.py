import csv
from pathlib import Path

import pytest
from scripts.collect_dataset import (
    add_urls_file,
    append_candidates,
    download_approved_candidates,
    format_public_datasets,
    index_local_ucf_drive,
    load_dataset_config,
    load_manifest,
    resolve_scenarios,
    search_youtube_candidates,
)


def test_config_and_resolve_scenarios():
    cfg = load_dataset_config(Path("configs/dataset_scenarios.yaml"))
    womens = resolve_scenarios(cfg, scenarios_arg="all", groups_arg="womens_safety")
    assert "stalking_following" in womens
    assert "harassment_cornering" in womens
    assert "road_accidents" not in womens

    public_txt = format_public_datasets(cfg)
    assert "RWF-2000" in public_txt
    assert "Staged_Womens_Safety" in public_txt

    with pytest.raises(ValueError, match="Unknown scenario"):
        resolve_scenarios(cfg, scenarios_arg="not_a_real_scenario")


def test_search_filters_dedup_and_manifest_resume(tmp_path):
    cfg = load_dataset_config(Path("configs/dataset_scenarios.yaml"))

    def fake_search(query: str, max_results: int):
        return [
            {"id": "vid_ok_1", "title": "Normal street", "duration": 25, "channel": "CamA"},
            {"id": "vid_live", "title": "Live cam", "duration": 30, "is_live": True},
            {"id": "vid_short", "title": "Too short", "duration": 2},
            {"id": "vid_long", "title": "Too long", "duration": 999},
            {"id": "vid_ok_1", "title": "Duplicate", "duration": 25},
        ]

    found = search_youtube_candidates(
        cfg,
        ["stalking_following"],
        max_results=5,
        min_duration_s=5,
        max_duration_s=180,
        search_fn=fake_search,
    )
    assert len(found) == 1
    assert found[0]["video_id"] == "vid_ok_1"
    assert found[0]["approved"] == "no"

    manifest = tmp_path / "web_candidates.csv"
    assert append_candidates(manifest, found) == 1
    assert append_candidates(manifest, found) == 0


def test_download_only_approved_and_resume(tmp_path):
    manifest = tmp_path / "web_candidates.csv"
    append_candidates(
        manifest,
        [
            {"video_id": "v1", "scenario": "stalking_following", "url": "https://example.com/1.mp4", "approved": "no"},
            {"video_id": "v2", "scenario": "stalking_following", "url": "https://example.com/2.mp4", "approved": "yes"},
        ],
    )

    calls: list[str] = []

    def fake_dl(url: str, out_dir: Path, video_id: str, max_mb: int, max_h: int) -> Path:
        calls.append(video_id)
        out_dir.mkdir(parents=True, exist_ok=True)
        p = out_dir / f"{video_id}.mp4"
        p.write_bytes(b"fake")
        return p

    def fake_probe(path: Path):
        return {"readable": "yes", "fps": "25.00", "frames": "100", "duration_s": "4.00", "width": "640", "height": "360", "size_mb": "0.01"}

    stats = download_approved_candidates(manifest, tmp_path / "raw", downloader_fn=fake_dl, verify_fn=fake_probe)
    assert stats == {"downloaded": 1, "failed": 0, "skipped_unapproved": 1, "skipped_done": 0}
    assert calls == ["v2"]

    # Re-run skips already downloaded v2
    stats2 = download_approved_candidates(manifest, tmp_path / "raw", downloader_fn=fake_dl, verify_fn=fake_probe)
    assert stats2["skipped_done"] == 1
    assert calls == ["v2"]

    rows = load_manifest(manifest)
    assert rows[1]["status"] == "downloaded"
    assert rows[1]["readable"] == "yes"


def test_add_urls_file(tmp_path):
    cfg = load_dataset_config(Path("configs/dataset_scenarios.yaml"))
    urls_txt = tmp_path / "urls.txt"
    urls_txt.write_text("# comment\nhttps://example.com/clip.mp4\nhttps://youtube.com/watch?v=abc123\n", encoding="utf-8")
    manifest = tmp_path / "web_candidates.csv"
    added = add_urls_file(urls_txt, "crowd_panic_stampede", manifest, cfg, approved=True)
    assert added == 2
    rows = load_manifest(manifest)
    assert all(r["approved"] == "yes" for r in rows)
    assert rows[0]["source_type"] == "direct_url"
    assert rows[1]["source_type"] == "youtube_url"


def test_index_local_ucf_drive(tmp_path):
    cfg = load_dataset_config(Path("configs/dataset_scenarios.yaml"))
    drive_root = tmp_path / "ext_ucf"
    for folder, fname in [
        ("Abuse", "Abuse001_x264.mp4"),
        ("Robbery", "Robbery001_x264.mp4"),
        ("Arson", "Arson001_x264.mp4"),
        ("Testing_Normal_Videos_Anomaly", "Normal_Videos_003_x264.mp4"),
    ]:
        d = drive_root / folder
        d.mkdir(parents=True, exist_ok=True)
        (d / fname).write_bytes(b"video")

    out_csv = tmp_path / "ext_manifest.csv"
    summary = index_local_ucf_drive(
        drive_root,
        cfg,
        out_manifest=out_csv,
        existing_splits_path=None,
        verify_video=False,
    )
    assert summary["total_videos"] == 4
    assert summary["by_role"]["core_v1_threat"] == 1
    assert summary["by_role"]["oos_stress_test"] == 1
    assert summary["by_role"]["additional_v2_candidates"] == 1
    assert summary["by_role"]["frozen_holdout_normal"] == 1

    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4
