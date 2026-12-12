"""Resumable 3D-CNN feature extractor for cached 3-second video window embeddings.

Feature specification (locked per AGENTS.md):
- Window length: 3.0 seconds
- Sampling: 3 clips per window, 16 frames per clip, stride 2
- Embedding: 512-d float32, L2-normalised per window
- Output: <FEATURE_DIR>/<Folder>/<video_stem>.npy and .json metadata
"""
from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

WINDOW_SECONDS = 3.0
CLIPS_PER_WINDOW = 3
FRAMES_PER_CLIP = 16
STRIDE = 2
FEATURE_DIM = 512
INPUT_SIZE = (112, 112)
VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov", ".mkv")

_KINETICS_MEAN = np.array([0.43216, 0.394666, 0.37645], dtype=np.float32)
_KINETICS_STD = np.array([0.22803, 0.22145, 0.216989], dtype=np.float32)


@dataclass(frozen=True)
class VideoItem:
    """Discovered video mapped to its class folder and output feature paths."""

    folder: str
    video_id: str
    video_path: Path
    npy_path: Path
    json_path: Path


def l2_normalize(features: np.ndarray) -> np.ndarray:
    """L2-normalise each row of a 2D (N, D) float32 feature array."""
    arr = np.asarray(features, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array, got shape {arr.shape}")
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, np.float32(1e-12))
    return (arr / norms).astype(np.float32, copy=False)


def compute_clip_indices(
    window_len: int,
    clips_per_window: int = CLIPS_PER_WINDOW,
    frames_per_clip: int = FRAMES_PER_CLIP,
    stride: int = STRIDE,
) -> np.ndarray:
    """Compute relative frame indices of shape (clips_per_window, frames_per_clip) within a window."""
    if window_len <= 0:
        raise ValueError(f"window_len must be positive, got {window_len}")
    span = (frames_per_clip - 1) * stride + 1
    if window_len >= span:
        max_start = window_len - span
    else:
        max_start = max(0, window_len - 1)
    starts = np.linspace(0, max_start, num=clips_per_window)
    offsets = np.arange(frames_per_clip) * stride
    indices = np.rint(starts[:, None] + offsets[None, :]).astype(np.int64)
    return np.clip(indices, 0, window_len - 1)


def sample_window_clips(
    window_frames: Sequence[np.ndarray],
    clips_per_window: int = CLIPS_PER_WINDOW,
    frames_per_clip: int = FRAMES_PER_CLIP,
    stride: int = STRIDE,
) -> np.ndarray:
    """Build normalized clip tensor of shape (clips_per_window, 3, frames_per_clip, H, W) from RGB frames."""
    indices = compute_clip_indices(len(window_frames), clips_per_window, frames_per_clip, stride)
    stacked = np.stack([np.stack([window_frames[i] for i in clip_idx], axis=0) for clip_idx in indices], axis=0)
    # stacked: (C_clips, T, H, W, 3) uint8 RGB -> float32 (C_clips, 3, T, H, W)
    arr = stacked.astype(np.float32) / np.float32(255.0)
    arr = (arr - _KINETICS_MEAN) / _KINETICS_STD
    return np.transpose(arr, (0, 4, 1, 2, 3)).astype(np.float32, copy=False)


def _folder_for_video(ucf_root: Path, video_path: Path) -> str:
    """Infer `<Folder>` as the top-level directory under `ucf_root` (or immediate parent)."""
    rel_parts = video_path.relative_to(ucf_root).parts
    if len(rel_parts) >= 2:
        # Handle nested archives like UCF_Crimes/Videos/<Folder>/<video>.mp4 by picking parent folder of the file
        return rel_parts[-2]
    return "root"


def discover_videos(
    ucf_root: Path,
    feature_dir: Path,
    folders: Sequence[str] | None = None,
) -> list[VideoItem]:
    """Find all video files under `ucf_root`, sorted deterministically by (folder, video_id)."""
    if not ucf_root.exists():
        raise FileNotFoundError(f"UCF_ROOT does not exist: {ucf_root}")

    wanted = set(folders) if folders else None
    items: list[VideoItem] = []
    for path in sorted(ucf_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        folder = _folder_for_video(ucf_root, path)
        if wanted is not None and folder not in wanted:
            continue
        video_id = path.stem
        out_dir = feature_dir / folder
        items.append(
            VideoItem(
                folder=folder,
                video_id=video_id,
                video_path=path,
                npy_path=out_dir / f"{video_id}.npy",
                json_path=out_dir / f"{video_id}.json",
            )
        )
    items.sort(key=lambda x: (x.folder, x.video_id))
    return items


def is_extracted(item: VideoItem) -> bool:
    """Return True if both `.npy` and `.json` exist, are valid, and have matching window counts."""
    if not (item.npy_path.exists() and item.json_path.exists()):
        return False
    try:
        meta = json.loads(item.json_path.read_text(encoding="utf-8"))
        n_windows = int(meta["n_windows"])
        arr = np.load(item.npy_path, mmap_mode="r")
        return arr.shape == (n_windows, FEATURE_DIM) and arr.dtype == np.float32 and n_windows > 0
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return False


def build_r3d18_embedder(
    device: str = "auto",
    weights: str = "default",
) -> tuple[Callable[[np.ndarray], np.ndarray], str]:
    """Load torchvision r3d_18 (512-d) inside function scope so CI tests stay torch-free."""
    import torch
    from torchvision.models.video import R3D_18_Weights, r3d_18

    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = device

    model_weights = R3D_18_Weights.DEFAULT if weights == "default" else None
    model = r3d_18(weights=model_weights)
    model.fc = torch.nn.Identity()
    model.eval()
    model.to(resolved_device)

    @torch.no_grad()
    def embed_clips(clips_batch: np.ndarray) -> np.ndarray:
        tensor = torch.from_numpy(clips_batch).to(resolved_device, non_blocking=True)
        out = model(tensor)
        return out.detach().cpu().numpy().astype(np.float32, copy=False)

    return embed_clips, resolved_device


def _iter_video_windows(
    video_path: Path,
    window_seconds: float = WINDOW_SECONDS,
    input_size: tuple[int, int] = INPUT_SIZE,
) -> tuple[float, int, list[tuple[float, float, list[np.ndarray]]]]:
    """Stream video sequentially, resizing frames to `input_size` RGB per 3 s window to bound RAM."""
    import cv2

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 1.0 or fps > 240.0:
        fps = 25.0
    win_frames = max(1, round(window_seconds * fps))
    min_trailing = max(1, win_frames // 3)

    windows: list[tuple[float, float, list[np.ndarray]]] = []
    buf: list[np.ndarray] = []
    total_frames = 0
    win_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            resized = cv2.resize(frame, input_size, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            buf.append(rgb)
            total_frames += 1

            if len(buf) == win_frames:
                start_s = round(win_idx * window_seconds, 4)
                end_s = round((win_idx + 1) * window_seconds, 4)
                windows.append((start_s, end_s, buf))
                buf = []
                win_idx += 1

        if buf and (not windows or len(buf) >= min_trailing):
            start_s = round(win_idx * window_seconds, 4)
            end_s = round(total_frames / fps, 4)
            windows.append((start_s, end_s, buf))
    finally:
        cap.release()

    if not windows:
        raise ValueError(f"Video contained zero readable frames: {video_path}")
    return fps, total_frames, windows


def extract_video_features(
    item: VideoItem,
    embed_clips: Callable[[np.ndarray], np.ndarray],
    window_batch_size: int = 16,
    backbone_name: str = "r3d_18",
) -> dict[str, Any]:
    """Extract L2-normalised (n_windows, 512) float32 features and write `.npy` + `.json` atomically."""
    t0 = time.perf_counter()
    fps, total_frames, windows = _iter_video_windows(item.video_path)

    all_embeddings: list[np.ndarray] = []
    window_ranges: list[list[float]] = []

    for i in range(0, len(windows), window_batch_size):
        chunk = windows[i : i + window_batch_size]
        clip_tensors = [sample_window_clips(frames) for _, _, frames in chunk]
        # Flatten (B_win, CLIPS_PER_WINDOW, 3, T, H, W) -> (B_win * CLIPS_PER_WINDOW, 3, T, H, W)
        flat = np.concatenate(clip_tensors, axis=0)
        clip_embs = embed_clips(flat).reshape(len(chunk), CLIPS_PER_WINDOW, FEATURE_DIM)
        win_embs = clip_embs.mean(axis=1)
        all_embeddings.append(win_embs)
        for start_s, end_s, _ in chunk:
            window_ranges.append([start_s, end_s])

    features = l2_normalize(np.concatenate(all_embeddings, axis=0))
    elapsed = time.perf_counter() - t0
    n_windows = int(features.shape[0])

    meta: dict[str, Any] = {
        "video_id": item.video_id,
        "folder": item.folder,
        "source_filename": item.video_path.name,
        "fps": round(fps, 3),
        "frame_count": total_frames,
        "duration_seconds": round(total_frames / fps, 3),
        "window_seconds": WINDOW_SECONDS,
        "clips_per_window": CLIPS_PER_WINDOW,
        "frames_per_clip": FRAMES_PER_CLIP,
        "stride": STRIDE,
        "backbone": backbone_name,
        "feature_dim": FEATURE_DIM,
        "l2_normalized": True,
        "n_windows": n_windows,
        "windows": window_ranges,
        "elapsed_seconds": round(elapsed, 4),
        "seconds_per_window": round(elapsed / n_windows, 5),
    }

    item.npy_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_npy = item.npy_path.with_name(f".{item.video_id}.tmp.npy")
    tmp_json = item.json_path.with_name(f".{item.video_id}.tmp.json")
    np.save(tmp_npy, features)
    tmp_json.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    os.replace(tmp_npy, item.npy_path)
    os.replace(tmp_json, item.json_path)
    return meta


def scan_summary(items: Sequence[VideoItem]) -> dict[str, dict[str, int]]:
    """Summarize discovered vs already-extracted videos per folder."""
    counts: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "done": 0, "todo": 0})
    for item in items:
        counts[item.folder]["total"] += 1
        if is_extracted(item):
            counts[item.folder]["done"] += 1
        else:
            counts[item.folder]["todo"] += 1
    return dict(sorted(counts.items()))


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Extract cached 3s 512-d video window features.")
    parser.add_argument("--ucf-root", type=Path, default=Path(os.environ.get("UCF_ROOT", "/content/ucf")))
    parser.add_argument(
        "--feature-dir",
        type=Path,
        default=Path(os.environ.get("FEATURE_DIR", "/content/drive/MyDrive/threat_project/features")),
    )
    parser.add_argument("--folders", nargs="*", default=None, help="Optional subset of folder names to process.")
    parser.add_argument("--scan", action="store_true", help="Report counts only without loading torch or extracting.")
    parser.add_argument("--limit", type=int, default=None, help="Max number of unextracted videos to process.")
    parser.add_argument("--window-batch-size", type=int, default=16, help="Windows per GPU forward pass.")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--weights", default="default", choices=["default", "none"])
    args = parser.parse_args(argv)

    items = discover_videos(args.ucf_root, args.feature_dir, args.folders)
    summary = scan_summary(items)

    total = sum(v["total"] for v in summary.values())
    done = sum(v["done"] for v in summary.values())
    todo_count = sum(v["todo"] for v in summary.values())

    print(f"UCF_ROOT={args.ucf_root} | FEATURE_DIR={args.feature_dir}")
    for folder, c in summary.items():
        print(f"  {folder}: total={c['total']} done={c['done']} todo={c['todo']}")
    print(f"TOTAL: total={total} done={done} todo={todo_count}")

    if args.scan:
        return 0

    todo_items = [item for item in items if not is_extracted(item)]
    if args.limit is not None:
        todo_items = todo_items[: max(0, args.limit)]

    if not todo_items:
        print("Nothing to extract.")
        return 0

    embed_clips, resolved_device = build_r3d18_embedder(device=args.device, weights=args.weights)
    print(f"Loaded r3d_18 on device={resolved_device} (weights={args.weights}); processing {len(todo_items)} videos")

    total_windows = 0
    total_elapsed = 0.0
    failures = 0

    for idx, item in enumerate(todo_items, 1):
        try:
            meta = extract_video_features(
                item,
                embed_clips=embed_clips,
                window_batch_size=args.window_batch_size,
            )
            total_windows += meta["n_windows"]
            total_elapsed += meta["elapsed_seconds"]
            print(
                f"[{idx}/{len(todo_items)}] {item.folder}/{item.video_id}: "
                f"{meta['n_windows']} windows in {meta['elapsed_seconds']:.2f}s "
                f"({meta['seconds_per_window']:.4f} s/window)"
            )
        except (OSError, ValueError, RuntimeError) as exc:
            failures += 1
            print(f"[{idx}/{len(todo_items)}] FAILED {item.folder}/{item.video_id}: {exc}")

    if total_windows > 0:
        print(
            f"Summary: {total_windows} windows in {total_elapsed:.2f}s "
            f"({total_elapsed / total_windows:.5f} s/window), failures={failures}"
        )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
