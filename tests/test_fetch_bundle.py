from scripts.fetch_bundle import ensure_bundle


def test_ensure_bundle_returns_false_when_unconfigured(tmp_path):
    dest = tmp_path / "models" / "ucf_bundle.pt"
    assert ensure_bundle(dest=dest, url="", gdrive_id="") is False


def test_ensure_bundle_skips_when_already_present(tmp_path):
    dest = tmp_path / "models" / "ucf_bundle.pt"
    dest.parent.mkdir(parents=True)
    dest.write_bytes(b"weights")
    assert ensure_bundle(dest=dest, url="", gdrive_id="") is True


def test_ensure_bundle_downloads_from_local_file_url(tmp_path):
    src = tmp_path / "src_bundle.pt"
    src.write_bytes(b"dummy-bundle-bytes")
    dest = tmp_path / "out" / "ucf_bundle.pt"
    assert ensure_bundle(dest=dest, url=src.as_uri(), gdrive_id="") is True
    assert dest.read_bytes() == b"dummy-bundle-bytes"
