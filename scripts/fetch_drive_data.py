#!/usr/bin/env python3
"""Fetch UCF-Crime clips from the team Google Drive and build a verified video manifest."""
from __future__ import annotations

import argparse
import csv
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import cv2
import requests
from gdown.exceptions import DownloadError
from requests.adapters import HTTPAdapter

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DRIVE_URL = "https://drive.google.com/drive/folders/1bwrKtO3TBWKU49LyjUrPwhiylzleN9e5"
DEFAULT_CLASSES: tuple[str, ...] = ("Abuse", "Assault", "Fighting", "RoadAccidents")
DEFAULT_SAMPLE_PLAN: dict[str, int] = {
    "Fighting": 5,
    "Assault": 5,
    "Abuse": 5,
    "RoadAccidents": 2,
}
DEFAULT_RAW_DIR = Path("data/raw/ucf_crime")
DEFAULT_MANIFEST_PATH = Path("data/manifests/ucf_crime_manifest.csv")
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})
MANIFEST_FIELDNAMES: list[str] = [
    "path",
    "class",
    "size_mb",
    "fps",
    "frames",
    "duration_s",
    "width",
    "height",
    "readable",
]

_HTML_SIZE_RE = re.compile(r"\((\d+(?:\.\d+)?)\s*([KMGT]?)\)", re.IGNORECASE)
_SIZE_MULTIPLIERS = {"": 1, "K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4}


def _import_gdown() -> Any:
    try:
        import gdown  # type: ignore[import-untyped]
    except ImportError as exc:  # pragma: no cover - runtime guard
        raise RuntimeError(
            "gdown is required to fetch Google Drive files. Install requirements-dev.txt first."
        ) from exc
    return gdown


def _is_access_or_quota_error(message: str) -> bool:
    low = message.lower()
    markers = (
        "permission",
        "cannot retrieve the public link",
        "failed to retrieve folder contents",
        "quota",
        "too many users",
        "403",
        "429",
        "unauthorized",
    )
    return any(m in low for m in markers)


def _print_manual_fallback(raw_dir: Path, folder_url: str, err: Exception | str) -> None:
    print(f"\nERROR during Google Drive access: {err}", file=sys.stderr)
    print(
        "Stopped downloading. Manual fallback:\n"
        f"  1. Open the team Drive folder in your browser or Google Drive for desktop:\n"
        f"     {folder_url}\n"
        f"  2. Copy the class subfolders into:\n"
        f"     {raw_dir}/<Class>/<filename>.mp4\n"
        "  3. Re-run this script (or pass --manifest-only) to index existing local clips.\n",
        file=sys.stderr,
    )


def _format_manifest_path(video_path: Path, repo_root: Path | None) -> str:
    if repo_root is not None:
        try:
            return video_path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            pass
    return video_path.as_posix()


def inspect_video_file(
    video_path: Path,
    class_name: str,
    repo_root: Path | None = _REPO_ROOT,
) -> dict[str, Any]:
    """Open one video file with OpenCV and return a manifest row dictionary."""
    size_mb = round(video_path.stat().st_size / (1024.0 * 1024.0), 4)
    fps = 0.0
    frames = 0
    width = 0
    height = 0
    readable = False

    cap = cv2.VideoCapture(str(video_path))
    try:
        if cap.isOpened():
            fps_val = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            fps = round(fps_val, 3) if fps_val > 0.0 else 0.0
            frames = round(float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0))
            width = round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0))
            height = round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0))
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                readable = True
                if width <= 0 or height <= 0:
                    height, width = frame.shape[:2]
    finally:
        cap.release()

    duration_s = round(frames / fps, 3) if (readable and fps > 0.0 and frames > 0) else 0.0
    return {
        "path": _format_manifest_path(video_path, repo_root),
        "class": class_name,
        "size_mb": size_mb,
        "fps": fps,
        "frames": frames,
        "duration_s": duration_s,
        "width": width,
        "height": height,
        "readable": readable,
    }


def build_ucf_manifest(
    raw_root: Path,
    out_csv: Path,
    repo_root: Path | None = _REPO_ROOT,
) -> list[dict[str, Any]]:
    """Scan ``raw_root/<Class>/*`` with OpenCV and write ``out_csv``."""
    rows: list[dict[str, Any]] = []
    if raw_root.exists():
        for class_dir in sorted((p for p in raw_root.iterdir() if p.is_dir()), key=lambda p: p.name):
            for file_path in sorted(class_dir.iterdir(), key=lambda p: p.name):
                if file_path.is_file() and file_path.suffix.lower() in VIDEO_EXTENSIONS:
                    rows.append(inspect_video_file(file_path, class_dir.name, repo_root=repo_root))

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def list_drive_entries(folder_url: str) -> list[tuple[str, str, str]]:
    """Return ``[(class_name, filename, file_id), ...]`` via gdown folder support."""
    gdown = _import_gdown()
    if not hasattr(gdown, "download_folder"):
        raise RuntimeError("Installed gdown version does not support download_folder().")

    items = gdown.download_folder(url=folder_url, skip_download=True, quiet=True)
    entries: list[tuple[str, str, str]] = []
    for item in items or []:
        rel = Path(str(getattr(item, "path", "")))
        parts = rel.parts
        if len(parts) < 2:
            continue
        class_name = parts[0]
        filename = parts[-1]
        file_id = str(getattr(item, "id", ""))
        if file_id and filename:
            entries.append((class_name, filename, file_id))
    return entries


_THREAD_LOCAL = threading.local()


def _get_worker_session() -> requests.Session:
    sess = getattr(_THREAD_LOCAL, "session", None)
    if sess is None:
        sess = requests.Session()
        adapter = HTTPAdapter(pool_connections=4, pool_maxsize=4)
        sess.mount("https://", adapter)
        _THREAD_LOCAL.session = sess
    return sess


def probe_drive_file_size(file_id: str, timeout: float = 15.0) -> int:
    """Query approximate file byte size via streamed HTTP GET headers without downloading body."""
    url = f"https://drive.google.com/uc?id={file_id}&export=download"
    sess = _get_worker_session()
    with sess.get(url, stream=True, timeout=timeout) as resp:
        if resp.status_code in (403, 429):
            raise PermissionError(
                f"HTTP {resp.status_code} while querying metadata for Drive file {file_id}"
            )
        resp.raise_for_status()
        content_length = resp.headers.get("Content-Length")
        content_disp = resp.headers.get("Content-Disposition", "")
        if content_disp and content_length and content_length.isdigit():
            return int(content_length)
        content_type = resp.headers.get("Content-Type", "").lower()
        if "text/html" in content_type:
            snippet = resp.raw.read(8192, decode_content=True).decode("utf-8", errors="ignore")
            match = _HTML_SIZE_RE.search(snippet)
            if match:
                val = float(match.group(1))
                unit = match.group(2).upper()
                return int(val * _SIZE_MULTIPLIERS.get(unit, 1))
            return 10**12
        return int(content_length) if (content_length and content_length.isdigit()) else 10**12


def _rank_smallest_files(
    entries: list[tuple[str, str, str]],
    max_workers: int = 10,
) -> list[tuple[str, str, str, int]]:
    """Attach byte sizes to ``[(class_name, filename, file_id), ...]`` and sort smallest first."""
    results: list[tuple[str, str, str, int]] = []
    total = len(entries)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        future_map = {
            pool.submit(probe_drive_file_size, file_id): (cls_name, fname, file_id)
            for cls_name, fname, file_id in entries
        }
        for done_idx, fut in enumerate(as_completed(future_map), start=1):
            cls_name, fname, file_id = future_map[fut]
            size_bytes = fut.result()
            results.append((cls_name, fname, file_id, size_bytes))
            if done_idx % 25 == 0 or done_idx == total:
                print(f"  probed {done_idx}/{total} files...", flush=True)
    results.sort(key=lambda row: (row[3], row[1]))
    return results


def _download_selected_entries(
    targets: list[tuple[str, str, str]],
    raw_dir: Path,
    folder_url: str,
) -> bool:
    """Download targets sequentially with resume; stop immediately on Drive auth/quota failures."""
    gdown = _import_gdown()
    for cls_name, fname, file_id in targets:
        dest = raw_dir / cls_name / fname
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.stat().st_size > 0:
            print(f"SKIP (exists): {dest.as_posix()}", flush=True)
            continue

        print(f"DOWNLOADING {cls_name}/{fname} (id={file_id}) -> {dest.as_posix()}", flush=True)
        try:
            out = gdown.download(id=file_id, output=str(dest), quiet=False, resume=True)
        except (DownloadError, requests.RequestException, OSError, RuntimeError) as exc:
            _print_manual_fallback(raw_dir, folder_url, exc)
            return False

        if out is None or not dest.exists() or dest.stat().st_size == 0:
            _print_manual_fallback(
                raw_dir,
                folder_url,
                f"gdown returned no file for {cls_name}/{fname} (id={file_id}).",
            )
            return False
    return True


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder-url", type=str, default=DEFAULT_DRIVE_URL, help="Google Drive folder URL")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW_DIR, help="Root directory for UCF-Crime clips")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST_PATH,
        help="Output manifest CSV path (default: data/manifests/ucf_crime_manifest.csv)",
    )
    parser.add_argument(
        "--classes",
        nargs="+",
        default=list(DEFAULT_CLASSES),
        help="Subfolder class names to process (default: Abuse Assault Fighting RoadAccidents)",
    )
    parser.add_argument("--list", action="store_true", help="List files available in the Drive folder and exit")
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Download the N smallest files per selected class",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Download every file in the selected classes",
    )
    parser.add_argument(
        "--manifest-only",
        action="store_true",
        help="Skip Drive access and rebuild the manifest from local files under --raw-dir",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run Drive listing/fetching and update ``data/manifests/ucf_crime_manifest.csv``."""
    args = build_parser().parse_args(argv)
    if args.samples is not None and args.all:
        raise ValueError("Choose either --samples N or --all, not both.")

    if args.manifest_only:
        rows = build_ucf_manifest(args.raw_dir, args.manifest)
        print(f"Manifest written: {args.manifest.as_posix()} ({len(rows)} files)")
        return 0

    try:
        entries = list_drive_entries(args.folder_url)
    except (DownloadError, requests.RequestException, OSError, RuntimeError) as exc:
        if _is_access_or_quota_error(str(exc)):
            _print_manual_fallback(args.raw_dir, args.folder_url, exc)
        else:
            print(f"ERROR listing Drive folder: {exc}", file=sys.stderr)
            print(
                "Note: gdown folder listing supports public 'Anyone with the link' folders "
                "and may be capped at 50 items per folder view.",
                file=sys.stderr,
            )
        rows = build_ucf_manifest(args.raw_dir, args.manifest)
        print(f"Manifest updated from existing local files: {args.manifest.as_posix()} ({len(rows)} files)")
        return 1

    by_class: dict[str, list[tuple[str, str, str]]] = defaultdict(list)
    for cls_name, fname, fid in entries:
        by_class[cls_name].append((cls_name, fname, fid))

    if args.list:
        print(f"Drive folder listing ({len(entries)} total files across {len(by_class)} classes):")
        hit_50 = False
        for cls_name in sorted(by_class):
            cls_entries = by_class[cls_name]
            note = " (reached 50-item listing view mark — check if truncated)" if len(cls_entries) == 50 else ""
            if len(cls_entries) == 50:
                hit_50 = True
            print(f"  {cls_name}: {len(cls_entries)} files{note}")
            for _, fname, fid in cls_entries[:5]:
                print(f"    - {fname} ({fid})")
            if len(cls_entries) > 5:
                print(f"    ... (+{len(cls_entries) - 5} more)")
        if hit_50:
            print(
                "\nNote: gdown's embedded folder view can cap unauthenticated folder listings "
                "at 50 files per folder; if a class has more than 50 clips, use Google Drive for desktop.",
                file=sys.stderr,
            )
        return 0

    if args.all:
        plan = {c: None for c in args.classes}
    elif args.samples is not None:
        plan = {c: int(args.samples) for c in args.classes}
    else:
        plan = {c: DEFAULT_SAMPLE_PLAN.get(c, 2) for c in args.classes}

    targets: list[tuple[str, str, str]] = []
    for cls_name, limit in plan.items():
        cls_entries = sorted(by_class.get(cls_name, []), key=lambda x: x[1])
        if not cls_entries:
            print(f"WARNING: class '{cls_name}' not found or empty in Drive listing.")
            continue
        if limit is None:
            targets.extend(cls_entries)
        else:
            print(f"Ranking {len(cls_entries)} files in {cls_name} to select {limit} smallest...", flush=True)
            try:
                ranked = _rank_smallest_files(cls_entries)
            except (DownloadError, PermissionError, requests.RequestException, OSError, RuntimeError) as exc:
                _print_manual_fallback(args.raw_dir, args.folder_url, exc)
                rows = build_ucf_manifest(args.raw_dir, args.manifest)
                print(f"Manifest updated from local files: {args.manifest.as_posix()} ({len(rows)} files)")
                return 1
            chosen = ranked[: max(0, limit)]
            for c_name, fname, fid, sz in chosen:
                print(f"  selected {c_name}/{fname} ({sz / (1024 * 1024):.2f} MiB)", flush=True)
                targets.append((c_name, fname, fid))

    download_ok = _download_selected_entries(targets, args.raw_dir, args.folder_url)
    rows = build_ucf_manifest(args.raw_dir, args.manifest)
    print(f"Manifest written: {args.manifest.as_posix()} ({len(rows)} files)")
    return 0 if download_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

