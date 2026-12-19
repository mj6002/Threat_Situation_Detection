#!/usr/bin/env python3
"""Multi-source dataset collector and external-drive indexer for Sentinel Vision v2.

Supports four safe, resumable workflows:
1. `--list-datasets`: show curated public research datasets and scenario mappings.
2. `--search`: discover public YouTube clip metadata into a reviewable CSV manifest
   (NO videos downloaded until reviewed and marked `approved=yes`).
3. `--urls-file` + `--download`: add curated URLs and download approved clips under
   gitignored `data/raw/web_collected/<scenario>/` with size/resolution caps and resume.
4. `--index-local <DIR>`: scan a connected external UCF-Crime drive, verify videos,
   label folder policy (including v1 OOS stress-test isolation), and export a CSV manifest.

Hard rules:
- No login cookies, no bot-evasion, and no CAPTCHA/paywall bypasses.
- Never commit downloaded videos; store everything under gitignored `data/raw/`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".avi", ".mov", ".mkv", ".webm"})
DEFAULT_CONFIG_PATH = Path("configs/dataset_scenarios.yaml")

WEB_MANIFEST_FIELDS: list[str] = [
    "video_id",
    "scenario",
    "group",
    "source_type",
    "query",
    "title",
    "url",
    "duration_s",
    "channel",
    "upload_date",
    "approved",
    "status",
    "local_path",
    "readable",
    "width",
    "height",
    "fps",
    "size_mb",
    "error",
]

LOCAL_MANIFEST_FIELDS: list[str] = [
    "video_id",
    "folder",
    "policy_role",
    "in_v1_splits",
    "path",
    "size_mb",
    "readable",
    "fps",
    "frames",
    "duration_s",
    "width",
    "height",
]

_TRUTHY = frozenset({"1", "true", "yes", "y", "approved"})


def load_dataset_config(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, Any]:
    """Load and lightly validate `configs/dataset_scenarios.yaml`."""
    if not config_path.exists():
        raise FileNotFoundError(f"Config not found: {config_path}")
    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(data.get("scenarios"), dict):
        raise TypeError(f"Missing 'scenarios' mapping in {config_path}")
    return data


def resolve_scenarios(
    config: dict[str, Any],
    scenarios_arg: str | None = None,
    groups_arg: str | None = None,
) -> list[str]:
    """Resolve comma-separated scenario names or group filters into ordered scenario keys."""
    all_scenarios: dict[str, dict[str, Any]] = config["scenarios"]
    if scenarios_arg and scenarios_arg.strip().lower() != "all":
        requested = [s.strip() for s in scenarios_arg.split(",") if s.strip()]
        unknown = [s for s in requested if s not in all_scenarios]
        if unknown:
            raise ValueError(f"Unknown scenario(s): {unknown}. Available: {sorted(all_scenarios)}")
        return requested

    if groups_arg and groups_arg.strip().lower() != "all":
        wanted_groups = {g.strip() for g in groups_arg.split(",") if g.strip()}
        selected = [k for k, v in all_scenarios.items() if str(v.get("group", "")) in wanted_groups]
        if not selected:
            raise ValueError(f"No scenarios matched group(s): {sorted(wanted_groups)}")
        return selected

    return list(all_scenarios.keys())


def load_manifest(manifest_path: Path, fieldnames: Sequence[str] = WEB_MANIFEST_FIELDS) -> list[dict[str, str]]:
    """Load an existing CSV manifest, returning empty list if it does not exist."""
    if not manifest_path.exists():
        return []
    with manifest_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        rows: list[dict[str, str]] = []
        for raw in reader:
            rows.append({k: str(raw.get(k, "") or "") for k in fieldnames})
    return rows


def save_manifest(
    manifest_path: Path,
    rows: Sequence[dict[str, Any]],
    fieldnames: Sequence[str] = WEB_MANIFEST_FIELDS,
) -> None:
    """Write CSV manifest atomically so disconnects never corrupt progress."""
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = manifest_path.with_suffix(manifest_path.suffix + ".part")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    os.replace(tmp, manifest_path)


def _candidate_key(row: dict[str, Any]) -> str:
    url = str(row.get("url", "")).strip()
    vid = str(row.get("video_id", "")).strip()
    return vid or url


def append_candidates(manifest_path: Path, candidates: Sequence[dict[str, Any]]) -> int:
    """Append deduplicated candidate rows to `manifest_path`; return count added."""
    existing = load_manifest(manifest_path)
    seen_ids = {r["video_id"] for r in existing if r["video_id"]}
    seen_urls = {r["url"] for r in existing if r["url"]}
    added = 0

    for cand in candidates:
        vid = str(cand.get("video_id", "")).strip()
        url = str(cand.get("url", "")).strip()
        if not url:
            continue
        if (vid and vid in seen_ids) or (url in seen_urls):
            continue
        row = {k: str(cand.get(k, "") if cand.get(k) is not None else "") for k in WEB_MANIFEST_FIELDS}
        row.setdefault("status", "pending")
        if not row["status"]:
            row["status"] = "pending"
        if not row["approved"]:
            row["approved"] = "no"
        existing.append(row)
        if vid:
            seen_ids.add(vid)
        seen_urls.add(url)
        added += 1

    save_manifest(manifest_path, existing)
    return added


def _default_ytdlp_search(query: str, max_results: int) -> list[dict[str, Any]]:
    """Run metadata-only YouTube search via `yt_dlp` without cookies or bypass tricks."""
    try:
        import yt_dlp  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is required for YouTube search/download. Install it with: pip install yt-dlp"
        ) from exc

    opts: dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "extract_flat": "in_playlist",
        "skip_download": True,
        "noplaylist": True,
        "ignoreerrors": True,
    }
    search_spec = f"ytsearch{max_results}:{query}"
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(search_spec, download=False)
    if not isinstance(info, dict):
        return []
    entries = info.get("entries") or []
    return [e for e in entries if isinstance(e, dict)]


def search_youtube_candidates(
    config: dict[str, Any],
    scenario_names: Sequence[str],
    max_results: int | None = None,
    min_duration_s: float | None = None,
    max_duration_s: float | None = None,
    search_fn: Callable[[str, int], list[dict[str, Any]]] | None = None,
) -> list[dict[str, Any]]:
    """Discover filtered public YouTube candidates across selected scenarios."""
    defaults = config.get("defaults", {})
    limit = int(max_results if max_results is not None else defaults.get("max_results_per_query", 8))
    min_dur = float(min_duration_s if min_duration_s is not None else defaults.get("min_duration_s", 5))
    max_dur = float(max_duration_s if max_duration_s is not None else defaults.get("max_duration_s", 180))
    fn = search_fn or _default_ytdlp_search

    candidates: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for scenario in scenario_names:
        meta = config["scenarios"][scenario]
        group = str(meta.get("group", "custom"))
        for query in meta.get("queries", []):
            entries = fn(str(query), limit)
            for ent in entries:
                if ent.get("is_live") or ent.get("live_status") in ("is_live", "is_upcoming"):
                    continue
                vid = str(ent.get("id", "")).strip()
                raw_url = str(ent.get("webpage_url") or ent.get("url") or "").strip()
                if not raw_url and vid:
                    raw_url = f"https://www.youtube.com/watch?v={vid}"
                elif raw_url and not raw_url.startswith("http"):
                    raw_url = f"https://www.youtube.com/watch?v={raw_url}"
                if not vid and raw_url:
                    vid = hashlib.sha1(raw_url.encode("utf-8")).hexdigest()[:12]
                if not vid or vid in seen_ids:
                    continue

                dur = ent.get("duration")
                if dur is not None:
                    try:
                        dur_f = float(dur)
                    except (TypeError, ValueError):
                        continue
                    if dur_f < min_dur or dur_f > max_dur:
                        continue
                    dur_str = f"{dur_f:.1f}"
                else:
                    dur_str = ""

                seen_ids.add(vid)
                candidates.append(
                    {
                        "video_id": vid,
                        "scenario": scenario,
                        "group": group,
                        "source_type": "youtube_search",
                        "query": str(query),
                        "title": str(ent.get("title", "")).replace("\n", " ").strip(),
                        "url": raw_url,
                        "duration_s": dur_str,
                        "channel": str(ent.get("channel") or ent.get("uploader") or "").strip(),
                        "upload_date": str(ent.get("upload_date", "")).strip(),
                        "approved": "no",
                        "status": "pending",
                    }
                )
    return candidates


def _is_direct_media_url(url: str) -> bool:
    parsed = urlparse(url)
    return Path(parsed.path).suffix.lower() in VIDEO_EXTENSIONS


def add_urls_file(
    urls_file: Path,
    scenario: str,
    manifest_path: Path,
    config: dict[str, Any],
    approved: bool = False,
) -> int:
    """Ingest user-curated URLs from a text file (one URL per line) into the manifest."""
    if not urls_file.exists():
        raise FileNotFoundError(f"URLs file not found: {urls_file}")
    if scenario not in config["scenarios"]:
        raise ValueError(f"Unknown scenario '{scenario}'. Available: {sorted(config['scenarios'])}")
    group = str(config["scenarios"][scenario].get("group", "custom"))

    rows: list[dict[str, Any]] = []
    for raw_line in urls_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if not line.startswith(("http://", "https://")):
            continue
        vid = hashlib.sha1(line.encode("utf-8")).hexdigest()[:12]
        src_type = "direct_url" if _is_direct_media_url(line) else "youtube_url"
        rows.append(
            {
                "video_id": f"url_{vid}",
                "scenario": scenario,
                "group": group,
                "source_type": src_type,
                "query": f"urls_file:{urls_file.name}",
                "title": "",
                "url": line,
                "approved": "yes" if approved else "no",
                "status": "pending",
            }
        )
    return append_candidates(manifest_path, rows)


def _probe_video_cv2(path: Path) -> dict[str, Any]:
    """Probe video readability and metadata using OpenCV (lazy import)."""
    info: dict[str, Any] = {
        "readable": "no",
        "fps": "",
        "frames": "",
        "duration_s": "",
        "width": "",
        "height": "",
        "size_mb": f"{path.stat().st_size / (1024 * 1024):.2f}" if path.exists() else "",
    }
    if not path.exists() or path.stat().st_size == 0:
        return info
    try:
        import cv2
    except ImportError:
        info["readable"] = "unknown_no_cv2"
        return info

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return info
    try:
        ok, _ = cap.read()
        if not ok:
            return info
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        dur = (frames / fps) if fps > 0 and frames > 0 else 0.0
        info.update(
            {
                "readable": "yes",
                "fps": f"{fps:.2f}" if fps > 0 else "",
                "frames": str(frames) if frames > 0 else "",
                "duration_s": f"{dur:.2f}" if dur > 0 else "",
                "width": str(width) if width > 0 else "",
                "height": str(height) if height > 0 else "",
            }
        )
    finally:
        cap.release()
    return info


def _download_direct_url(url: str, dest: Path, max_filesize_mb: int) -> Path:
    """Stream a direct public video URL to disk with strict max size cap."""
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    max_bytes = max_filesize_mb * 1024 * 1024
    written = 0
    try:
        with requests.get(url, stream=True, timeout=30) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if not chunk:
                        continue
                    written += len(chunk)
                    if written > max_bytes:
                        raise ValueError(f"Exceeded max_filesize_mb ({max_filesize_mb} MB)")
                    fh.write(chunk)
        os.replace(tmp, dest)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    return dest


def _default_download_media(url: str, out_dir: Path, video_id: str, max_filesize_mb: int, max_height: int) -> Path:
    """Download one approved video URL (direct HTTP video or public YouTube via yt-dlp)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if _is_direct_media_url(url):
        ext = Path(urlparse(url).path).suffix.lower() or ".mp4"
        return _download_direct_url(url, out_dir / f"{video_id}{ext}", max_filesize_mb)

    try:
        import yt_dlp  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "yt-dlp is required to download YouTube clips. Install it with: pip install yt-dlp"
        ) from exc

    ffmpeg_loc: str | None = None
    try:
        import imageio_ffmpeg  # type: ignore[import-not-found]

        ffmpeg_loc = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ffmpeg_loc = None

    opts: dict[str, Any] = {
        "outtmpl": str(out_dir / f"{video_id}.%(ext)s"),
        "format": f"best[height<={max_height}][ext=mp4]/bestvideo[height<={max_height}]+bestaudio/best[height<={max_height}]",
        "merge_output_format": "mp4",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "max_filesize": max_filesize_mb * 1024 * 1024,
        "retries": 2,
    }
    if ffmpeg_loc:
        opts["ffmpeg_location"] = ffmpeg_loc

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            if isinstance(info, dict):
                filename = ydl.prepare_filename(info)
                mp4_path = Path(filename).with_suffix(".mp4")
                if mp4_path.exists():
                    return mp4_path
                cand = Path(filename)
                if cand.exists():
                    return cand
    except yt_dlp.utils.DownloadError as exc:
        raise RuntimeError(str(exc)) from exc
    matches = sorted(p for p in out_dir.glob(f"{video_id}.*") if p.suffix.lower() in VIDEO_EXTENSIONS)
    if not matches:
        raise FileNotFoundError(f"Download completed without media file for {video_id}")
    return matches[0]


def download_approved_candidates(
    manifest_path: Path,
    out_root: Path,
    max_filesize_mb: int = 50,
    max_height: int = 720,
    limit: int | None = None,
    auto_approve: bool = False,
    downloader_fn: Callable[[str, Path, str, int, int], Path] | None = None,
    verify_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> dict[str, int]:
    """Download approved manifest rows atomically and update manifest after each video."""
    rows = load_manifest(manifest_path)
    if not rows:
        return {"downloaded": 0, "failed": 0, "skipped_unapproved": 0, "skipped_done": 0}

    dl_fn = downloader_fn or _default_download_media
    probe_fn = verify_fn or _probe_video_cv2

    stats = {"downloaded": 0, "failed": 0, "skipped_unapproved": 0, "skipped_done": 0}
    processed = 0

    for row in rows:
        if row["status"] == "downloaded" and row["local_path"] and Path(row["local_path"]).exists():
            stats["skipped_done"] += 1
            continue
        is_approved = auto_approve or (row["approved"].strip().lower() in _TRUTHY)
        if not is_approved:
            stats["skipped_unapproved"] += 1
            continue
        if limit is not None and processed >= limit:
            break

        processed += 1
        scenario = row["scenario"] or "uncategorized"
        vid = _candidate_key(row).replace("/", "_").replace("\\", "_")
        target_dir = out_root / scenario
        try:
            media_path = dl_fn(row["url"], target_dir, vid, max_filesize_mb, max_height)
            meta = probe_fn(media_path)
            row["local_path"] = media_path.as_posix()
            row["status"] = "downloaded" if meta.get("readable") != "no" else "unreadable"
            row["readable"] = str(meta.get("readable", ""))
            row["width"] = str(meta.get("width", ""))
            row["height"] = str(meta.get("height", ""))
            row["fps"] = str(meta.get("fps", ""))
            row["size_mb"] = str(meta.get("size_mb", ""))
            if meta.get("duration_s"):
                row["duration_s"] = str(meta["duration_s"])
            row["error"] = ""
            stats["downloaded"] += 1
            print(f"[OK] {scenario}/{media_path.name} ({row['size_mb']} MB, readable={row['readable']})")
        except (OSError, ValueError, RuntimeError) as exc:
            row["status"] = "failed"
            row["error"] = str(exc)[:240]
            stats["failed"] += 1
            print(f"[FAIL] {scenario}/{vid}: {exc}")
        finally:
            save_manifest(manifest_path, rows)

    return stats


def _classify_ucf_folder(folder_name: str, policy: dict[str, list[str]]) -> str:
    for role, folders in policy.items():
        if folder_name in folders:
            return role
    return "other"


def _load_v1_split_ids(splits_path: Path | None) -> set[str]:
    if splits_path is None or not splits_path.exists():
        return set()
    data = json.loads(splits_path.read_text(encoding="utf-8"))
    ids: set[str] = set()
    for fold in data.get("folds", []):
        for key in ("train", "val"):
            for rec in fold.get(key, []):
                if rec.get("video_id"):
                    ids.add(str(rec["video_id"]))
    for key in ("final_test_normal", "stress_test_oos"):
        for rec in data.get(key, []):
            if rec.get("video_id"):
                ids.add(str(rec["video_id"]))
    return ids


def index_local_ucf_drive(
    root_dir: Path,
    config: dict[str, Any],
    out_manifest: Path = Path("data/manifests/external_ucf_manifest.csv"),
    existing_splits_path: Path | None = Path("data/splits/ucf_cv_splits.json"),
    verify_video: bool = True,
    probe_fn: Callable[[Path], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Index a connected external UCF-Crime folder without copying raw videos."""
    if not root_dir.exists():
        raise FileNotFoundError(f"External directory not found: {root_dir}")

    policy: dict[str, list[str]] = config.get("ucf_folder_policy", {})
    v1_ids = _load_v1_split_ids(existing_splits_path)
    p_fn = probe_fn or _probe_video_cv2

    rows: list[dict[str, Any]] = []
    by_folder: Counter[str] = Counter()
    by_role: Counter[str] = Counter()
    unreadable = 0

    for path in sorted(root_dir.rglob("*")):
        if not (path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS):
            continue
        folder = path.parent.name
        role = _classify_ucf_folder(folder, policy)
        in_v1 = "yes" if path.stem in v1_ids else "no"
        meta = (
            p_fn(path)
            if verify_video
            else {
                "readable": "skipped",
                "fps": "",
                "frames": "",
                "duration_s": "",
                "width": "",
                "height": "",
                "size_mb": f"{path.stat().st_size / (1024 * 1024):.2f}",
            }
        )
        if meta.get("readable") == "no":
            unreadable += 1

        by_folder[folder] += 1
        by_role[role] += 1
        rows.append(
            {
                "video_id": path.stem,
                "folder": folder,
                "policy_role": role,
                "in_v1_splits": in_v1,
                "path": path.as_posix(),
                "size_mb": meta["size_mb"],
                "readable": meta["readable"],
                "fps": meta["fps"],
                "frames": meta["frames"],
                "duration_s": meta["duration_s"],
                "width": meta["width"],
                "height": meta["height"],
            }
        )

    save_manifest(out_manifest, rows, fieldnames=LOCAL_MANIFEST_FIELDS)
    return {
        "total_videos": len(rows),
        "unreadable": unreadable,
        "by_folder": dict(sorted(by_folder.items())),
        "by_role": dict(sorted(by_role.items())),
        "manifest_path": out_manifest.as_posix(),
    }


def format_public_datasets(config: dict[str, Any]) -> str:
    """Format curated public benchmark dataset catalog as readable text."""
    lines = ["Public Benchmark Datasets (Manual License Review Required):", ""]
    for ds in config.get("public_datasets", []):
        scenarios = ", ".join(ds.get("scenarios", []))
        lines.append(f"- {ds['name']} -> {ds['target_dir']}")
        lines.append(f"  Scenarios: {scenarios}")
        lines.append(f"  Source:    {ds['source']}")
        if ds.get("kaggle_cmd"):
            lines.append(f"  Command:   {ds['kaggle_cmd']}")
        if ds.get("notes"):
            lines.append(f"  Notes:     {ds['notes']}")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--manifest", type=Path, default=None, help="Override web candidates CSV manifest.")
    parser.add_argument("--out-dir", type=Path, default=None, help="Override raw download output folder.")

    parser.add_argument("--list-datasets", action="store_true", help="Print curated public datasets catalog.")
    parser.add_argument("--search", action="store_true", help="Search YouTube metadata into CSV (no downloads).")
    parser.add_argument("--scenarios", default="all", help="Comma-separated scenario names or 'all'.")
    parser.add_argument("--groups", default=None, help="Filter by group: core_threat,womens_safety,public_safety,hard_negative.")
    parser.add_argument("--max-per-query", type=int, default=None)
    parser.add_argument("--min-duration", type=float, default=None)
    parser.add_argument("--max-duration", type=float, default=None)

    parser.add_argument("--urls-file", type=Path, default=None, help="Add curated URLs from a text file.")
    parser.add_argument("--url-scenario", default=None, help="Scenario label for --urls-file entries.")
    parser.add_argument("--approve-urls", action="store_true", help="Mark --urls-file rows as approved=yes.")

    parser.add_argument("--download", action="store_true", help="Download approved rows from CSV manifest.")
    parser.add_argument("--auto-approve", action="store_true", help="Download pending rows without approved=yes.")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of downloads in this run.")
    parser.add_argument("--max-filesize-mb", type=int, default=None)
    parser.add_argument("--max-height", type=int, default=None)

    parser.add_argument("--index-local", type=Path, default=None, help="Scan a local/external UCF-Crime directory.")
    parser.add_argument("--local-manifest", type=Path, default=Path("data/manifests/external_ucf_manifest.csv"))
    parser.add_argument("--no-probe", action="store_true", help="Skip OpenCV readability check during --index-local.")
    args = parser.parse_args(argv)

    config = load_dataset_config(args.config)
    defaults = config.get("defaults", {})
    manifest_path = args.manifest or Path(defaults.get("manifest_path", "data/manifests/web_candidates.csv"))
    out_dir = args.out_dir or Path(defaults.get("raw_output_dir", "data/raw/web_collected"))
    max_mb = int(args.max_filesize_mb or defaults.get("max_filesize_mb", 50))
    max_h = int(args.max_height or defaults.get("max_height", 720))

    did_work = False

    if args.list_datasets:
        did_work = True
        print(format_public_datasets(config))

    if args.urls_file is not None:
        did_work = True
        if not args.url_scenario:
            parser.error("--url-scenario is required when using --urls-file")
        added = add_urls_file(args.urls_file, args.url_scenario, manifest_path, config, approved=args.approve_urls)
        print(f"Added {added} curated URL(s) to {manifest_path}")

    if args.search:
        did_work = True
        selected = resolve_scenarios(config, args.scenarios, args.groups)
        print(f"Searching metadata for {len(selected)} scenario(s): {', '.join(selected)}")
        found = search_youtube_candidates(
            config,
            selected,
            max_results=args.max_per_query,
            min_duration_s=args.min_duration,
            max_duration_s=args.max_duration,
        )
        added = append_candidates(manifest_path, found)
        print(
            f"Found {len(found)} filtered candidate(s); added {added} new row(s) to {manifest_path}.\n"
            "Review the CSV, set `approved=yes` for desired rows, then run with `--download`."
        )

    if args.download:
        did_work = True
        stats = download_approved_candidates(
            manifest_path=manifest_path,
            out_root=out_dir,
            max_filesize_mb=max_mb,
            max_height=max_h,
            limit=args.limit,
            auto_approve=args.auto_approve,
        )
        print(f"Download summary: {json.dumps(stats)}")

    if args.index_local is not None:
        did_work = True
        summary = index_local_ucf_drive(
            root_dir=args.index_local,
            config=config,
            out_manifest=args.local_manifest,
            verify_video=not args.no_probe,
        )
        print(json.dumps(summary, indent=2))

    if not did_work:
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
