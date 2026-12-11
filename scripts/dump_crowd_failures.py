#!/usr/bin/env python3
"""Save image strips (first/mid/last frame + flow heatmap) and JSON metadata for top-k failures."""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from threat_detection.detectors.crowd import dense_flow, to_gray_small
from threat_detection.detectors.crowd_eval_utils import (
    iter_sliding_segments,
    join_scores_and_labels,
    load_csv_dicts,
)


def _resolve_clip(clip_path_str: str) -> Path:
    p = Path(clip_path_str)
    if p.exists():
        return p
    alt = _REPO_ROOT / clip_path_str
    return alt if alt.exists() else p


def _make_failure_strip(frames: list[np.ndarray], crowd_cfg: Mapping[str, Any]) -> np.ndarray:
    """Create a horizontal strip: [first | middle | last | optical-flow heatmap]."""
    max_width = int(crowd_cfg["max_width"])
    first = frames[0]
    mid = frames[len(frames) // 2]
    last = frames[-1]

    g_first = to_gray_small(first, max_width=max_width)
    h, w = g_first.shape[:2]

    def _resize_bgr(frame_bgr: np.ndarray) -> np.ndarray:
        return cv2.resize(frame_bgr, (w, h), interpolation=cv2.INTER_AREA)

    g_prev = to_gray_small(frames[max(0, len(frames) // 2 - 1)], max_width=max_width)
    g_curr = to_gray_small(frames[min(len(frames) - 1, len(frames) // 2)], max_width=max_width)
    if g_prev.shape != g_curr.shape:
        g_curr = cv2.resize(g_curr, (g_prev.shape[1], g_prev.shape[0]), interpolation=cv2.INTER_AREA)
    flow = dense_flow(g_prev, g_curr, crowd_cfg) if g_prev.size > 0 else np.zeros((h, w, 2), dtype=np.float32)

    mag = np.hypot(flow[..., 0], flow[..., 1]) if flow.size > 0 else np.zeros((h, w), dtype=np.float32)
    max_val = float(np.max(mag)) if mag.size > 0 else 0.0
    norm = np.clip((mag / max(max_val, 1e-6)) * 255.0, 0, 255).astype(np.uint8)
    heatmap = cv2.applyColorMap(norm, cv2.COLORMAP_JET)

    return np.hstack([_resize_bgr(first), _resize_bgr(mid), _resize_bgr(last), heatmap])


def dump_failures(
    scores_path: Path,
    labels_path: Path,
    config_path: Path,
    out_dir: Path,
    k: int = 4,
    threshold_override: float | None = None,
    scene_filter: str | None = None,
    hop_seconds: float | None = None,
) -> tuple[int, int]:
    """Save top-k false positives and false negatives as image strips + JSON sidecars."""
    with config_path.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}

    sampling_cfg = cfg["sampling"]
    every_seconds = float(sampling_cfg["every_seconds"])
    frames_per_segment = int(sampling_cfg["frames_per_segment"])
    crowd_cfg = cfg["crowd"]
    hop = float(hop_seconds) if hop_seconds is not None else float(crowd_cfg.get("eval_hop_s", 0.5))
    threshold = (
        float(threshold_override)
        if threshold_override is not None
        else float(crowd_cfg.get("eval_threshold", 0.5))
    )
    min_confidence = float(cfg.get("fusion", {}).get("min_confidence", 0.3))

    joined = join_scores_and_labels(load_csv_dicts(scores_path), load_csv_dicts(labels_path))
    if scene_filter is not None:
        joined = [r for r in joined if str(r["scene_id"]) == scene_filter]

    fps: list[dict[str, Any]] = []
    fns: list[dict[str, Any]] = []
    for r in joined:
        y_true = int(r["label"])
        score = float(r["score"])
        conf = float(r["confidence"])
        y_pred = 1 if (score >= threshold and conf >= min_confidence) else 0
        if y_true == 0 and y_pred == 1:
            fps.append(r)
        elif y_true == 1 and y_pred == 0:
            fns.append(r)

    fps.sort(key=lambda r: float(r["score"]), reverse=True)
    fns.sort(key=lambda r: float(r["score"]))
    selected = [("fp", i + 1, r) for i, r in enumerate(fps[:k])] + [("fn", i + 1, r) for i, r in enumerate(fns[:k])]

    needed_by_clip: dict[str, set[int]] = defaultdict(set)
    for _, _, r in selected:
        needed_by_clip[str(r["clip_path"])].add(int(r["seg_idx"]))

    segment_cache: dict[tuple[str, int], list[np.ndarray]] = {}
    for clip_str, indices in needed_by_clip.items():
        resolved = _resolve_clip(clip_str)
        for seg_idx, seg in enumerate(
            iter_sliding_segments(
                str(resolved),
                every_seconds=every_seconds,
                frames_per_segment=frames_per_segment,
                hop_seconds=hop,
            )
        ):
            if seg_idx in indices:
                segment_cache[(clip_str, seg_idx)] = [np.asarray(f) for f in seg.frames]

    out_dir.mkdir(parents=True, exist_ok=True)
    fp_saved, fn_saved = 0, 0
    for kind, rank, r in selected:
        clip_str = str(r["clip_path"])
        seg_idx = int(r["seg_idx"])
        frames = segment_cache.get((clip_str, seg_idx))
        if not frames:
            continue

        score = float(r["score"])
        conf = float(r["confidence"])
        stem = f"{kind}_{rank:02d}_{Path(clip_str).stem}_seg{seg_idx}_s{score:.2f}_c{conf:.2f}"
        png_path = out_dir / f"{stem}.png"
        json_path = out_dir / f"{stem}.json"

        strip = _make_failure_strip(frames, crowd_cfg)
        cv2.imwrite(str(png_path), strip)
        json_path.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")

        if kind == "fp":
            fp_saved += 1
        else:
            fn_saved += 1

    return fp_saved, fn_saved


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, required=True, help="Cached scores CSV from score_crowd_dataset.py")
    parser.add_argument("--labels", type=Path, required=True, help="Segment labels CSV from make_segment_labels.py")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Config YAML path (default: configs/default.yaml)",
    )
    parser.add_argument("--threshold", type=float, default=None, help="Score threshold override")
    parser.add_argument("--k", type=int, default=4, help="Max top failures per kind (FP / FN) to dump (default: 4)")
    parser.add_argument("--scene", type=str, default=None, help="Optional scene_id filter (e.g. held-out test scene)")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("outputs/failures/crowd"),
        help="Output directory for strips and JSON sidecars (default: outputs/failures/crowd)",
    )
    parser.add_argument(
        "--hop",
        type=float,
        default=None,
        help="Sliding-window hop in seconds (default: crowd.eval_hop_s; 0 = non-overlapping)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Dump top-k false positive and false negative strips."""
    args = build_parser().parse_args(argv)
    fp_cnt, fn_cnt = dump_failures(
        scores_path=args.scores,
        labels_path=args.labels,
        config_path=args.config,
        out_dir=args.out_dir,
        k=args.k,
        threshold_override=args.threshold,
        scene_filter=args.scene,
        hop_seconds=args.hop,
    )
    print(f"dumped_fp={fp_cnt} | dumped_fn={fn_cnt} | dir={args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

