#!/usr/bin/env python3
"""Detect cuts in concatenated UMN video (threshold, spike, or auto mode), save before/after pairs, and split clips."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

DEFAULT_UMN_SCENE_LAYOUT = "0-1452:2,1453-5595:6,5596-end:3"


def compute_frame_diffs(video_path: Path) -> tuple[list[float], float, int, tuple[int, int]]:
    """Read ``video_path`` and return per-frame mean absolute BGR diffs, fps, frame count, and size."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video source: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if fps <= 0.0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    ok, prev_frame = cap.read()
    if not ok:
        cap.release()
        return [], fps, 0, (width, height)

    diffs: list[float] = [0.0]
    try:
        while True:
            ok, curr_frame = cap.read()
            if not ok:
                break
            diffs.append(float(np.mean(cv2.absdiff(curr_frame, prev_frame))))
            prev_frame = curr_frame
    finally:
        cap.release()

    return diffs, fps, len(diffs), (width, height)


def compute_spike_ratios(diffs: list[float], spike_window: int = 15) -> list[float]:
    """Compute ``diff[i] / median(neighbor_diffs)`` using ``spike_window`` frames on each side."""
    n = len(diffs)
    ratios = [0.0] * n
    w = max(1, int(spike_window))
    for i in range(1, n):
        if diffs[i] <= 0.0:
            continue
        left = [diffs[j] for j in range(max(1, i - w), i)]
        right = [diffs[j] for j in range(i + 1, min(n, i + w + 1))]
        neighbors = left + right
        if not neighbors:
            continue
        med = float(np.median(neighbors))
        ratios[i] = diffs[i] / max(med, 1e-6)
    return ratios


def select_cuts(
    diffs: list[float],
    ratios: list[float],
    fps: float,
    mode: str = "threshold",
    threshold: float = 8.0,
    spike_ratio: float = 4.0,
    min_gap_seconds: float = 5.0,
) -> list[tuple[int, float, float, float, float]]:
    """Select cut frames as ``(frame_idx, timestamp_s, diff, ratio, score)``."""
    min_gap_frames = max(1, round(min_gap_seconds * fps))
    last_cut_idx = -min_gap_frames
    cuts: list[tuple[int, float, float, float, float]] = []

    for idx in range(1, len(diffs)):
        is_cut = diffs[idx] >= threshold if mode == "threshold" else ratios[idx] >= spike_ratio
        if is_cut and (idx - last_cut_idx) >= min_gap_frames:
            score = diffs[idx] if mode == "threshold" else ratios[idx]
            cuts.append((idx, idx / fps, diffs[idx], ratios[idx], score))
            last_cut_idx = idx

    return cuts


def parse_scene_layout(layout_arg: str, total_frames: int) -> list[tuple[int, int, int]]:
    """Parse ``start-end:num_sequences,...`` into ``[(start, end, num_sequences), ...]``."""
    scenes: list[tuple[int, int, int]] = []
    for raw in layout_arg.split(","):
        token = raw.strip()
        if not token:
            continue
        if ":" not in token or "-" not in token:
            raise ValueError(f"Invalid scene layout item '{token}', expected 'start-end:num_sequences'")
        span_str, seq_str = token.split(":", 1)
        s_str, e_str = span_str.split("-", 1)
        start = int(s_str.strip())
        end = total_frames - 1 if e_str.strip().lower() == "end" else int(e_str.strip())
        num_seq = int(seq_str.strip())
        if start < 0 or end >= total_frames or start > end or num_seq < 1:
            raise ValueError(f"Invalid scene bounds or count in '{token}' (total_frames={total_frames})")
        scenes.append((start, end, num_seq))
    if not scenes:
        raise ValueError("--scene-layout produced no valid scenes")
    return scenes


def compute_scene_foreground_fractions(
    video_path: Path,
    scenes: list[tuple[int, int, int]],
    total_frames: int,
    bg_threshold: int = 22,
    sample_count: int = 40,
) -> list[float]:
    """Estimate per-scene median background and return per-frame foreground fraction."""
    sample_targets: dict[int, int] = {}
    for scene_idx, (s_start, s_end, _) in enumerate(scenes):
        count = min(sample_count, s_end - s_start + 1)
        for f_idx in np.linspace(s_start, s_end, count, dtype=int):
            sample_targets[int(f_idx)] = scene_idx

    samples_by_scene: list[list[np.ndarray]] = [[] for _ in scenes]
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video source: {video_path}")

    idx = 0
    try:
        while idx < total_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in sample_targets:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                samples_by_scene[sample_targets[idx]].append(cv2.GaussianBlur(gray, (5, 5), 0))
            idx += 1
    finally:
        cap.release()

    backgrounds = [np.median(s_list, axis=0).astype(np.uint8) for s_list in samples_by_scene]

    fg_fracs = [0.0] * total_frames
    kernel = np.ones((3, 3), dtype=np.uint8)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video source: {video_path}")

    idx = 0
    scene_ptr = 0
    try:
        while idx < total_frames:
            ok, frame = cap.read()
            if not ok:
                break
            while scene_ptr < len(scenes) and idx > scenes[scene_ptr][1]:
                scene_ptr += 1
            if scene_ptr < len(scenes) and scenes[scene_ptr][0] <= idx <= scenes[scene_ptr][1]:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                blur = cv2.GaussianBlur(gray, (5, 5), 0)
                diff = cv2.absdiff(blur, backgrounds[scene_ptr])
                _, mask = cv2.threshold(diff, int(bg_threshold), 255, cv2.THRESH_BINARY)
                mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
                fg_fracs[idx] = float(np.count_nonzero(mask) / mask.size)
            idx += 1
    finally:
        cap.release()

    return fg_fracs


def select_auto_cuts(
    diffs: list[float],
    ratios: list[float],
    fg_fracs: list[float],
    scenes: list[tuple[int, int, int]],
    fps: float,
    spike_ratio: float = 4.0,
    fg_before_max: float = 0.08,
    fg_weight: float = 20.0,
    min_gap_seconds: float = 10.0,
) -> list[tuple[int, float, float, float, float]]:
    """Select fixed cross-scene cuts plus constrained per-scene internal cuts.

    Each candidate frame ``f`` requires ``ratios[f] >= spike_ratio`` and receives score
    ``ratios[f] * (1.0 + fg_weight * fg_bonus)``, where ``fg_bonus = max(0, after_fg - before_fg)``
    when ``before_fg <= fg_before_max`` (empty -> crowd transition).
    """
    min_gap_frames = max(1, round(min_gap_seconds * fps))
    selected: list[tuple[int, float, float, float, float]] = []

    for scene_idx, (s_start, s_end, num_seq) in enumerate(scenes):
        if scene_idx > 0 and s_start > 0:
            selected.append((s_start, s_start / fps, diffs[s_start], ratios[s_start], ratios[s_start]))

        needed = num_seq - 1
        if needed <= 0:
            continue

        lo = s_start + min_gap_frames
        hi = s_end - min_gap_frames
        if lo > hi:
            lo = s_start + 5
            hi = s_end - 6

        scored: list[tuple[float, int]] = []
        for f in range(max(1, lo), min(len(diffs) - 1, hi) + 1):
            b_lo = max(s_start, f - 5)
            a_hi = min(s_end + 1, f + 6)
            before_fg = float(np.mean(fg_fracs[b_lo:f])) if f > b_lo else 0.0
            after_fg = float(np.mean(fg_fracs[f:a_hi])) if a_hi > f else 0.0
            fg_bonus = max(0.0, after_fg - before_fg) if before_fg <= fg_before_max else 0.0
            score = ratios[f] * (1.0 + fg_weight * fg_bonus) if ratios[f] >= spike_ratio else 0.0
            scored.append((score, f))

        scored.sort(key=lambda pair: pair[0], reverse=True)
        picked_frames: list[int] = []
        for score, f in scored:
            if all(abs(f - existing) >= min_gap_frames for existing in picked_frames):
                picked_frames.append(f)
                selected.append((f, f / fps, diffs[f], ratios[f], score))
                if len(picked_frames) == needed:
                    break

    selected.sort(key=lambda item: item[0])
    return selected


def parse_cuts(cuts_arg: str, total_frames: int) -> list[int]:
    """Parse, sort, and validate explicit cut frame indices from ``--cuts``."""
    parts = [p.strip() for p in cuts_arg.split(",") if p.strip()]
    if not parts:
        raise ValueError("--cuts must contain at least one frame index")
    values = sorted(int(p) for p in parts)
    if len(set(values)) != len(values):
        raise ValueError(f"--cuts contains duplicate frame indices: {values}")
    for val in values:
        if val < 1 or val >= total_frames:
            raise ValueError(f"Cut frame {val} out of valid range [1, {total_frames - 1}]")
    return values


def parse_ranges(ranges_arg: str, total_frames: int) -> list[tuple[int, int]]:
    """Parse ``a-b,c-d,...`` frame ranges and validate bounds."""
    ranges: list[tuple[int, int]] = []
    for raw in ranges_arg.split(","):
        token = raw.strip()
        if not token:
            continue
        if "-" not in token:
            raise ValueError(f"Invalid range '{token}', expected 'start-end'")
        a_str, b_str = token.split("-", 1)
        a, b = int(a_str.strip()), int(b_str.strip())
        if a < 0 or a > b:
            raise ValueError(f"Invalid frame range {a}-{b}")
        b_clamped = min(b, total_frames - 1)
        if a <= b_clamped:
            ranges.append((a, b_clamped))
    if not ranges:
        raise ValueError("--ranges produced no valid frame ranges")
    return ranges


def top_k_candidates(
    diffs: list[float],
    ratios: list[float],
    fps: float,
    top_k: int,
    frame_range: tuple[int, int] | None = None,
) -> list[tuple[int, float, float, float]]:
    """Return top ``top_k`` frames by spike ratio (sorted by frame index)."""
    if top_k <= 0 or len(diffs) < 2:
        return []
    lo = 1 if frame_range is None else max(1, frame_range[0])
    hi = len(diffs) - 1 if frame_range is None else min(len(diffs) - 1, frame_range[1])
    if lo > hi:
        return []

    ranked = sorted(range(lo, hi + 1), key=lambda i: ratios[i], reverse=True)[:top_k]
    ranked.sort()
    return [(i, i / fps, diffs[i], ratios[i]) for i in ranked]


def _annotate_tile(frame: np.ndarray, label: str) -> np.ndarray:
    annotated = frame.copy()
    cv2.rectangle(annotated, (0, 0), (annotated.shape[1], 22), (0, 0, 0), thickness=-1)
    cv2.putText(annotated, label, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (0, 255, 255), 1)
    return annotated


def _read_needed_frames(video_path: Path, frame_indices: set[int]) -> dict[int, np.ndarray]:
    if not frame_indices:
        return {}
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video source: {video_path}")
    max_idx = max(frame_indices)
    captured: dict[int, np.ndarray] = {}
    idx = 0
    try:
        while idx <= max_idx:
            ok, frame = cap.read()
            if not ok:
                break
            if idx in frame_indices:
                captured[idx] = frame
            idx += 1
    finally:
        cap.release()
    return captured


def save_before_after_pairs(
    video_path: Path,
    sequence_starts: list[int],
    fps: float,
    thumbs_dir: Path,
    candidate_groups: list[tuple[str, list[tuple[int, float, float, float]]]] | None = None,
    auto_new_cuts: list[tuple[int, float, float, float, float]] | None = None,
    auto_dir: Path | None = None,
) -> tuple[list[Path], list[Path], list[Path]]:
    """Save side-by-side before/after frame pairs for cuts, candidates, and auto-discovered cuts."""
    needed: set[int] = set()
    for f_idx in sequence_starts:
        needed.add(f_idx)
        if f_idx > 0:
            needed.add(f_idx - 1)
    for _, cands in candidate_groups or []:
        for f_idx, _, _, _ in cands:
            needed.add(f_idx)
            if f_idx > 0:
                needed.add(f_idx - 1)
    for f_idx, _, _, _, _ in auto_new_cuts or []:
        needed.add(f_idx)
        if f_idx > 0:
            needed.add(f_idx - 1)

    frames = _read_needed_frames(video_path, needed)
    thumbs_dir.mkdir(parents=True, exist_ok=True)

    cut_paths: list[Path] = []
    for seq_num, f_idx in enumerate(sequence_starts, start=1):
        if f_idx not in frames:
            continue
        after = frames[f_idx]
        if f_idx == 0:
            before = np.zeros_like(after)
            left = _annotate_tile(before, f"START | seq {seq_num:02d}")
        else:
            before = frames.get(f_idx - 1, np.zeros_like(after))
            left = _annotate_tile(before, f"before f={f_idx - 1} | t={(f_idx - 1) / fps:.2f}s")
        right = _annotate_tile(after, f"seq {seq_num:02d} after f={f_idx} | t={f_idx / fps:.2f}s")
        pair = np.hstack([left, right])
        out_path = thumbs_dir / f"seq_{seq_num:02d}_frame_{f_idx:06d}.png"
        cv2.imwrite(str(out_path), pair)
        cut_paths.append(out_path)

    cand_paths: list[Path] = []
    if candidate_groups:
        cand_dir = thumbs_dir / "candidates"
        cand_dir.mkdir(parents=True, exist_ok=True)
        for prefix, cands in candidate_groups:
            for f_idx, t_s, _diff, ratio in cands:
                if f_idx not in frames or (f_idx - 1) not in frames:
                    continue
                left = _annotate_tile(frames[f_idx - 1], f"before f={f_idx - 1}")
                right = _annotate_tile(frames[f_idx], f"after f={f_idx} | t={t_s:.2f}s | r={ratio:.1f}")
                pair = np.hstack([left, right])
                out_path = cand_dir / f"{prefix}cand_f{f_idx:06d}.png"
                cv2.imwrite(str(out_path), pair)
                cand_paths.append(out_path)

    auto_paths: list[Path] = []
    if auto_new_cuts and auto_dir is not None:
        auto_dir.mkdir(parents=True, exist_ok=True)
        for f_idx, t_s, _diff, ratio, score in auto_new_cuts:
            if f_idx not in frames or (f_idx - 1) not in frames:
                continue
            left = _annotate_tile(frames[f_idx - 1], f"before f={f_idx - 1} | t={(f_idx - 1) / fps:.2f}s")
            right = _annotate_tile(frames[f_idx], f"after f={f_idx} | t={t_s:.2f}s | s={score:.1f} r={ratio:.1f}")
            pair = np.hstack([left, right])
            out_path = auto_dir / f"auto_f{f_idx:06d}.png"
            cv2.imwrite(str(out_path), pair)
            auto_paths.append(out_path)

    return cut_paths, cand_paths, auto_paths


def parse_scenes(scenes_arg: str, expected_count: int) -> list[str]:
    """Parse comma-separated scene IDs and validate count against ``expected_count``."""
    scenes = [s.strip() for s in scenes_arg.split(",") if s.strip()]
    if len(scenes) != expected_count:
        raise ValueError(f"--scenes has {len(scenes)} entries, expected {expected_count} sequences")
    return scenes


def write_split_clips(
    video_path: Path,
    sequence_starts: list[int],
    scenes: list[str],
    out_dir: Path,
    fps: float,
    frame_size: tuple[int, int],
) -> list[Path]:
    """Split ``video_path`` at ``sequence_starts`` and write ``umn_s<scene>_q<NN>.avi`` clips."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise OSError(f"Cannot open video source: {video_path}")

    fourcc = cv2.VideoWriter_fourcc(*"MJPG")
    written: list[Path] = []
    writer: cv2.VideoWriter | None = None
    starts_set = set(sequence_starts)
    start_to_seq = {f_idx: i for i, f_idx in enumerate(sequence_starts)}

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx in starts_set:
                if writer is not None:
                    writer.release()
                seq_idx = start_to_seq[frame_idx]
                out_path = out_dir / f"umn_s{scenes[seq_idx]}_q{seq_idx + 1:02d}.avi"
                writer = cv2.VideoWriter(str(out_path), fourcc, fps, frame_size)
                if not writer.isOpened():
                    raise OSError(f"Failed to open VideoWriter for {out_path}")
                written.append(out_path)
            if writer is not None:
                writer.write(frame)
            frame_idx += 1
    finally:
        if writer is not None:
            writer.release()
        cap.release()

    return written


def build_parser() -> argparse.ArgumentParser:
    """Create CLI parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--video",
        type=Path,
        default=Path("data/raw/umn/Crowd-Activity-All.avi"),
        help="Path to concatenated UMN video (default: data/raw/umn/Crowd-Activity-All.avi)",
    )
    parser.add_argument(
        "--mode",
        choices=["threshold", "spike", "auto"],
        default="threshold",
        help="Cut detection mode: threshold, local-median spike, or scene-constrained auto (default: threshold)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=8.0,
        help="Mean absolute pixel difference threshold in threshold mode (default: 8.0)",
    )
    parser.add_argument(
        "--spike-window",
        type=int,
        default=15,
        help="Number of neighbor frames on each side for local median in spike/auto mode (default: 15)",
    )
    parser.add_argument(
        "--spike-ratio",
        type=float,
        default=4.0,
        help="Minimum diff / local_median ratio to trigger a cut in spike/auto mode (default: 4.0)",
    )
    parser.add_argument(
        "--min-gap-seconds",
        type=float,
        default=5.0,
        help="Minimum gap in seconds between consecutive cuts in threshold/spike mode (default: 5.0)",
    )
    parser.add_argument(
        "--auto-min-gap-seconds",
        type=float,
        default=10.0,
        help="Minimum gap in seconds between cuts in auto mode (default: 10.0)",
    )
    parser.add_argument(
        "--scene-layout",
        type=str,
        default=DEFAULT_UMN_SCENE_LAYOUT,
        help=f'Scene spans & sequence counts for auto mode (default: "{DEFAULT_UMN_SCENE_LAYOUT}")',
    )
    parser.add_argument(
        "--bg-threshold",
        type=int,
        default=22,
        help="Grayscale diff from scene median background to mark foreground in auto mode (default: 22)",
    )
    parser.add_argument(
        "--fg-before-max",
        type=float,
        default=0.08,
        help="Max before-cut foreground fraction eligible for empty->crowd jump bonus in auto mode (default: 0.08)",
    )
    parser.add_argument(
        "--fg-weight",
        type=float,
        default=20.0,
        help="Weight on foreground jump bonus in auto mode (default: 20.0)",
    )
    parser.add_argument(
        "--known-cuts",
        type=str,
        default=None,
        help='Optional comma-separated known cuts; in auto mode, --auto-dir saves only new cuts',
    )
    parser.add_argument(
        "--auto-dir",
        type=Path,
        default=Path("outputs/umn_cuts/auto"),
        help="Directory for before/after thumbnails of auto-discovered cuts (default: outputs/umn_cuts/auto)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=0,
        help="Print top-K frames by spike ratio (sorted by frame index) and save candidate pairs (default: 0)",
    )
    parser.add_argument(
        "--ranges",
        type=str,
        default=None,
        help='Optional frame ranges "a-b,c-d,..." restricting --top-k per range',
    )
    parser.add_argument(
        "--cuts",
        type=str,
        default=None,
        help='Explicit comma-separated cut frame indices "f1,f2,..." (skips detection)',
    )
    parser.add_argument(
        "--thumbs-dir",
        type=Path,
        default=Path("outputs/umn_cuts"),
        help="Directory to save before/after cut thumbnails (default: outputs/umn_cuts)",
    )
    parser.add_argument("--write", action="store_true", help="Write split .avi clips to --out-dir")
    parser.add_argument(
        "--scenes",
        type=str,
        default=None,
        help='Comma-separated scene IDs per sequence (e.g. "1,1,2,2,2,2,2,2,3,3,3")',
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/raw/umn/clips"),
        help="Output directory for split clips (default: data/raw/umn/clips)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Detect cuts, optionally inspect --top-k spikes, save before/after pairs, and split clips."""
    args = build_parser().parse_args(argv)
    diffs, fps, total_frames, frame_size = compute_frame_diffs(args.video)
    if total_frames == 0:
        print("empty video: 0 frames")
        return 1

    ratios = compute_spike_ratios(diffs, spike_window=args.spike_window)
    auto_new_cuts: list[tuple[int, float, float, float, float]] = []

    if args.cuts is not None:
        explicit_cuts = parse_cuts(args.cuts, total_frames=total_frames)
        cuts = [(f, f / fps, diffs[f], ratios[f], ratios[f]) for f in explicit_cuts]
        mode_desc = "explicit --cuts"
    elif args.mode == "auto":
        scenes_cfg = parse_scene_layout(args.scene_layout, total_frames=total_frames)
        fg_fracs = compute_scene_foreground_fractions(
            args.video,
            scenes=scenes_cfg,
            total_frames=total_frames,
            bg_threshold=args.bg_threshold,
        )
        cuts = select_auto_cuts(
            diffs=diffs,
            ratios=ratios,
            fg_fracs=fg_fracs,
            scenes=scenes_cfg,
            fps=fps,
            spike_ratio=args.spike_ratio,
            fg_before_max=args.fg_before_max,
            fg_weight=args.fg_weight,
            min_gap_seconds=args.auto_min_gap_seconds,
        )
        known = parse_cuts(args.known_cuts, total_frames=total_frames) if args.known_cuts else []
        auto_new_cuts = [c for c in cuts if not any(abs(c[0] - k) <= 3 for k in known)]
        mode_desc = "mode=auto"
    else:
        cuts = select_cuts(
            diffs=diffs,
            ratios=ratios,
            fps=fps,
            mode=args.mode,
            threshold=args.threshold,
            spike_ratio=args.spike_ratio,
            min_gap_seconds=args.min_gap_seconds,
        )
        mode_desc = f"mode={args.mode}"

    print(
        f"video={args.video} | {mode_desc} | fps={fps:.2f} | "
        f"total_frames={total_frames} | cuts_detected={len(cuts)}"
    )
    for cut_idx, (frame_idx, timestamp_s, diff, ratio, score) in enumerate(cuts, start=1):
        print(
            f"  cut {cut_idx:02d}: frame={frame_idx} | time={timestamp_s:.2f}s | "
            f"diff={diff:.2f} | ratio={ratio:.2f} | score={score:.2f}"
        )

    candidate_groups: list[tuple[str, list[tuple[int, float, float, float]]]] = []
    if args.top_k > 0:
        if args.ranges:
            for a, b in parse_ranges(args.ranges, total_frames=total_frames):
                cands = top_k_candidates(diffs, ratios, fps, args.top_k, frame_range=(a, b))
                candidate_groups.append((f"range_{a}_{b}_", cands))
                print(f"top-{args.top_k} candidates in range {a}-{b} (sorted by frame):")
                for f_idx, t_s, diff, ratio in cands:
                    print(f"  frame={f_idx} | time={t_s:.2f}s | diff={diff:.2f} | ratio={ratio:.2f}")
        else:
            cands = top_k_candidates(diffs, ratios, fps, args.top_k, frame_range=None)
            candidate_groups.append(("", cands))
            print(f"top-{args.top_k} candidates overall (sorted by frame):")
            for f_idx, t_s, diff, ratio in cands:
                print(f"  frame={f_idx} | time={t_s:.2f}s | diff={diff:.2f} | ratio={ratio:.2f}")

    sequence_starts = [0] + [frame_idx for frame_idx, _, _, _, _ in cuts]
    cut_thumbs, cand_thumbs, auto_thumbs = save_before_after_pairs(
        video_path=args.video,
        sequence_starts=sequence_starts,
        fps=fps,
        thumbs_dir=args.thumbs_dir,
        candidate_groups=candidate_groups,
        auto_new_cuts=auto_new_cuts,
        auto_dir=args.auto_dir,
    )
    print(
        f"sequences={len(sequence_starts)} | cut_pairs={len(cut_thumbs)} | "
        f"candidate_pairs={len(cand_thumbs)} | auto_pairs={len(auto_thumbs)} | dir={args.thumbs_dir}"
    )

    if args.write:
        if not args.scenes:
            raise ValueError("--scenes is required when --write is set")
        scenes = parse_scenes(args.scenes, expected_count=len(sequence_starts))
        written = write_split_clips(args.video, sequence_starts, scenes, args.out_dir, fps, frame_size)
        print(f"clips_written={len(written)} | dir={args.out_dir}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
