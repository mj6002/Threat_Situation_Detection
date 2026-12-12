#!/usr/bin/env python3
"""Optional startup helper to fetch `models/ucf_bundle.pt` in hosted containers."""
from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path


def ensure_bundle(
    dest: Path = Path("models/ucf_bundle.pt"),
    url: str | None = None,
    gdrive_id: str | None = None,
) -> bool:
    """Ensure `dest` exists by downloading from `url` or `gdrive_id` when configured.

    Returns True if `dest` is present after the call, False if unconfigured/skipped.
    """
    if dest.exists() and dest.stat().st_size > 0:
        return True

    resolved_url = (url if url is not None else os.environ.get("UCF_BUNDLE_URL", "")).strip()
    resolved_gid = (gdrive_id if gdrive_id is not None else os.environ.get("UCF_BUNDLE_GDRIVE_ID", "")).strip()

    if not resolved_url and not resolved_gid:
        print(
            f"{dest} not found and neither UCF_BUNDLE_URL nor UCF_BUNDLE_GDRIVE_ID is set; "
            "starting without UCF bundle."
        )
        return False

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".pt.part")

    if resolved_gid:
        import gdown  # type: ignore[import-not-found]

        gdown.download(id=resolved_gid, output=str(tmp), quiet=False)
    else:
        urllib.request.urlretrieve(resolved_url, str(tmp))

    if not tmp.exists() or tmp.stat().st_size == 0:
        raise RuntimeError(f"Failed to download non-empty bundle to {dest}")
    os.replace(tmp, dest)
    print(f"Downloaded bundle -> {dest}")
    return True


def main() -> int:
    try:
        ensure_bundle()
    except (OSError, urllib.error.URLError, RuntimeError) as exc:
        print(f"Warning: could not fetch ucf_bundle.pt ({exc}); continuing startup.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
