"""Dataset audit and leakage-free video-level stratified CV splits.

Enforces AGENTS.md hard rules:
- Testing_Normal_Videos_Anomaly is strictly isolated in `final_test_normal`.
- Arrest, Robbery, Shooting, Burglary are excluded from training and stored in `stress_test_oos`.
- Only IDs, folder names, and class labels are written (no file paths, features, or secrets).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from threat_detection.features.extract import VIDEO_EXTENSIONS, _folder_for_video

THREAT_FOLDERS = frozenset({"Abuse", "Assault", "Fighting", "RoadAccidents"})
TRAIN_NORMAL_FOLDERS = frozenset({"Training_Normal_Videos_Anomaly", "z_Normal_Videos_event"})
FINAL_TEST_NORMAL_FOLDERS = frozenset({"Testing_Normal_Videos_Anomaly"})
OOS_STRESS_FOLDERS = frozenset({"Arrest", "Robbery", "Shooting", "Burglary"})

_CLIP_SUFFIX_RE = re.compile(r"(_(?:x264|part\d+|clip\d+|seg\d+))$", re.IGNORECASE)


@dataclass(frozen=True)
class VideoRecord:
    """IDs-only metadata record for a video."""

    video_id: str
    folder: str
    label: str
    is_threat: bool
    group_key: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "video_id": self.video_id,
            "folder": self.folder,
            "label": self.label,
            "is_threat": self.is_threat,
        }


def scene_group_key(folder: str, video_id: str) -> str:
    """Derive a scene/source grouping key so related clips stay in the same fold."""
    base = _CLIP_SUFFIX_RE.sub("", video_id)
    return f"{folder}/{base}"


def label_for_folder(folder: str) -> tuple[str, bool] | None:
    """Return (label, is_threat) for known dataset folders, or None if unknown."""
    if folder in THREAT_FOLDERS:
        return folder, True
    if folder in TRAIN_NORMAL_FOLDERS or folder in FINAL_TEST_NORMAL_FOLDERS:
        return "Normal", False
    if folder in OOS_STRESS_FOLDERS:
        return folder, True
    return None


def scan_records(root: Path, from_features: bool = False) -> list[VideoRecord]:
    """Discover video IDs from either `UCF_ROOT` (video files) or `FEATURE_DIR` (.json metadata)."""
    if not root.exists():
        raise FileNotFoundError(f"Root directory does not exist: {root}")

    seen: dict[tuple[str, str], VideoRecord] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if from_features:
            if path.suffix.lower() != ".json":
                continue
        elif path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue

        folder = _folder_for_video(root, path)
        info = label_for_folder(folder)
        if info is None:
            continue
        label, is_threat = info
        video_id = path.stem
        key = (folder, video_id)
        seen[key] = VideoRecord(
            video_id=video_id,
            folder=folder,
            label=label,
            is_threat=is_threat,
            group_key=scene_group_key(folder, video_id),
        )
    return sorted(seen.values(), key=lambda r: (r.folder, r.video_id))


def build_cv_splits(
    records: Sequence[VideoRecord],
    n_folds: int = 5,
    seed: int = 42,
) -> dict[str, Any]:
    """Build deterministic, group-aware, stratified CV folds with strict leakage isolation."""
    if n_folds < 2:
        raise ValueError(f"n_folds must be >= 2, got {n_folds}")

    cv_pool: list[VideoRecord] = []
    final_test_normal: list[VideoRecord] = []
    stress_test_oos: list[VideoRecord] = []

    for rec in records:
        if rec.folder in FINAL_TEST_NORMAL_FOLDERS:
            final_test_normal.append(rec)
        elif rec.folder in OOS_STRESS_FOLDERS:
            stress_test_oos.append(rec)
        elif rec.folder in THREAT_FOLDERS or rec.folder in TRAIN_NORMAL_FOLDERS:
            cv_pool.append(rec)

    # Group records by (folder, group_key) so clips from the same source never split across folds.
    by_folder_groups: dict[str, list[list[VideoRecord]]] = defaultdict(list)
    grouped: dict[tuple[str, str], list[VideoRecord]] = defaultdict(list)
    for rec in cv_pool:
        grouped[(rec.folder, rec.group_key)].append(rec)

    for (folder, _), grp in sorted(grouped.items()):
        by_folder_groups[folder].append(sorted(grp, key=lambda r: r.video_id))

    rng = random.Random(seed)
    folds_val: list[list[VideoRecord]] = [[] for _ in range(n_folds)]

    for folder in sorted(by_folder_groups):
        groups = by_folder_groups[folder]
        rng.shuffle(groups)
        # Assign largest groups greedily to the fold with fewest items of this folder
        groups.sort(key=len, reverse=True)
        fold_folder_counts = [0] * n_folds
        for grp in groups:
            target_fold = min(range(n_folds), key=lambda f: (fold_folder_counts[f], len(folds_val[f]), f))
            folds_val[target_fold].extend(grp)
            fold_folder_counts[target_fold] += len(grp)

    folds_out: list[dict[str, Any]] = []
    for val_idx in range(n_folds):
        val_recs = sorted(folds_val[val_idx], key=lambda r: (r.folder, r.video_id))
        train_recs: list[VideoRecord] = []
        for idx, grp in enumerate(folds_val):
            if idx != val_idx:
                train_recs.extend(grp)
        train_recs.sort(key=lambda r: (r.folder, r.video_id))
        folds_out.append(
            {
                "fold": val_idx,
                "train": [r.to_dict() for r in train_recs],
                "val": [r.to_dict() for r in val_recs],
            }
        )

    splits = {
        "schema_version": 1,
        "seed": seed,
        "n_folds": n_folds,
        "summary": {
            "cv_total": len(cv_pool),
            "cv_by_folder": dict(sorted(Counter(r.folder for r in cv_pool).items())),
            "final_test_normal_count": len(final_test_normal),
            "stress_test_oos_by_folder": dict(sorted(Counter(r.folder for r in stress_test_oos).items())),
        },
        "folds": folds_out,
        "final_test_normal": [r.to_dict() for r in sorted(final_test_normal, key=lambda r: (r.folder, r.video_id))],
        "stress_test_oos": [r.to_dict() for r in sorted(stress_test_oos, key=lambda r: (r.folder, r.video_id))],
    }
    validate_splits(splits)
    return splits


def validate_splits(splits: dict[str, Any]) -> None:
    """Verify zero leakage across CV folds and strict isolation of holdout/OOS sets."""
    forbidden_in_cv = FINAL_TEST_NORMAL_FOLDERS | OOS_STRESS_FOLDERS
    seen_val_ids: set[tuple[str, str]] = set()

    for fold in splits["folds"]:
        train_ids = {(r["folder"], r["video_id"]) for r in fold["train"]}
        val_ids = {(r["folder"], r["video_id"]) for r in fold["val"]}

        for folder, _ in train_ids | val_ids:
            if folder in forbidden_in_cv:
                raise ValueError(f"Leakage violation: forbidden folder {folder} found in CV fold {fold['fold']}")

        overlap = train_ids & val_ids
        if overlap:
            raise ValueError(f"Leakage violation in fold {fold['fold']}: train/val overlap {sorted(overlap)[:3]}")

        train_groups = {scene_group_key(f, vid) for f, vid in train_ids}
        val_groups = {scene_group_key(f, vid) for f, vid in val_ids}
        grp_overlap = train_groups & val_groups
        if grp_overlap:
            raise ValueError(f"Group leakage violation in fold {fold['fold']}: {sorted(grp_overlap)[:3]}")

        val_dup = seen_val_ids & val_ids
        if val_dup:
            raise ValueError(f"Duplicate val video across folds: {sorted(val_dup)[:3]}")
        seen_val_ids.update(val_ids)


def audit_videos(ucf_root: Path) -> dict[str, Any]:
    """Audit raw video files under `UCF_ROOT` using OpenCV (imported lazily)."""
    import cv2

    records = scan_records(ucf_root, from_features=False)
    by_folder: dict[str, dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "unreadable": [], "total_seconds": 0.0}
    )

    for path in sorted(ucf_root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in VIDEO_EXTENSIONS:
            continue
        folder = _folder_for_video(ucf_root, path)
        by_folder[folder]["count"] += 1
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            by_folder[folder]["unreadable"].append(path.name)
            cap.release()
            continue
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        cap.release()
        if frames <= 0 or fps <= 0.0:
            by_folder[folder]["unreadable"].append(path.name)
        else:
            by_folder[folder]["total_seconds"] += frames / fps

    return {
        "known_records": len(records),
        "folders": {k: dict(v) for k, v in sorted(by_folder.items())},
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit dataset and generate leakage-free CV splits.")
    parser.add_argument("--source-dir", type=Path, default=Path(os.environ.get("UCF_ROOT", "/content/ucf")))
    parser.add_argument("--from-features", action="store_true", help="Scan `.json` metadata in FEATURE_DIR.")
    parser.add_argument("--out", type=Path, default=Path("data/splits/ucf_cv_splits.json"))
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--audit-videos", action="store_true", help="Open each video with cv2 to check readability.")
    args = parser.parse_args(argv)

    records = scan_records(args.source_dir, from_features=args.from_features)
    if not records:
        print(f"No recognized dataset records found under {args.source_dir}")
        return 1

    splits = build_cv_splits(records, n_folds=args.n_folds, seed=args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(splits, indent=2), encoding="utf-8")
    print(f"Wrote splits to {args.out}: {json.dumps(splits['summary'])}")

    if args.audit_videos and not args.from_features:
        report = audit_videos(args.source_dir)
        print("Video audit:", json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
