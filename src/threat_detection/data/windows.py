"""Verified event window loading, validation, and 3-second feature window alignment."""
from __future__ import annotations

import csv
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EventInterval:
    """Verified threat time interval in seconds for one video."""

    folder: str
    video_id: str
    start_s: float
    end_s: float
    source: str = "verified"


def _extract_folder_and_id(video_path_str: str, cls_name: str) -> tuple[str, str]:
    p = Path(video_path_str.strip())
    folder = cls_name.strip() or (p.parent.name if p.parent.name else "unknown")
    return folder, p.stem


def load_verified_events_csv(csv_path: Path) -> list[EventInterval]:
    """Load verified event intervals from CSV matching `data/labels/ucf_events.template.csv`."""
    if not csv_path.exists():
        raise FileNotFoundError(f"Verified events CSV not found: {csv_path}")

    intervals: list[EventInterval] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(line for line in fh if line.strip() and not line.lstrip().startswith("#"))
        for row_idx, row in enumerate(reader, 1):
            folder, video_id = _extract_folder_and_id(row["video_path"], row["class"])
            start_s = float(row["event_start_s"])
            end_s = float(row["event_end_s"])
            if start_s < 0.0 or end_s <= start_s:
                raise ValueError(f"Row {row_idx} invalid interval [{start_s}, {end_s}] for {folder}/{video_id}")
            intervals.append(
                EventInterval(
                    folder=folder,
                    video_id=video_id,
                    start_s=start_s,
                    end_s=end_s,
                    source=(row.get("source") or "verified").strip(),
                )
            )
    return intervals


def parse_uca_annotations(uca_json_path: Path, allowed_folders: Sequence[str] | None = None) -> list[EventInterval]:
    """Parse external UCA-style JSON timestamps (`{"Abuse001_x264": {"timestamps": [[s, e], ...]}}`).

    Note: Per AGENTS.md, raw UCA files must never be committed; only verified intervals are exported.
    """
    raw: dict[str, Any] = json.loads(uca_json_path.read_text(encoding="utf-8"))
    allowed = set(allowed_folders) if allowed_folders else None
    intervals: list[EventInterval] = []

    for key, payload in sorted(raw.items()):
        # Infer folder prefix from UCF naming convention (e.g. Abuse001_x264 -> Abuse)
        folder = "".join(ch for ch in key.split("_")[0] if ch.isalpha())
        if allowed is not None and folder not in allowed:
            continue
        spans = payload.get("timestamps", []) if isinstance(payload, dict) else []
        for span in spans:
            if not isinstance(span, (list, tuple)) or len(span) != 2:
                continue
            start_s, end_s = float(span[0]), float(span[1])
            if 0.0 <= start_s < end_s:
                intervals.append(
                    EventInterval(
                        folder=folder,
                        video_id=Path(key).stem,
                        start_s=start_s,
                        end_s=end_s,
                        source="uca",
                    )
                )
    return intervals


def overlap_fraction(win_start: float, win_end: float, event_start: float, event_end: float) -> float:
    """Fraction of the window `[win_start, win_end]` covered by `[event_start, event_end]`."""
    dur = win_end - win_start
    if dur <= 0.0:
        return 0.0
    inter = max(0.0, min(win_end, event_end) - max(win_start, event_start))
    return inter / dur


def align_windows_to_events(
    window_ranges: Sequence[Sequence[float]],
    events: Sequence[EventInterval],
    min_overlap: float = 0.5,
) -> list[int]:
    """Label each `[start_s, end_s]` feature window as 1 (event) or 0 (normal/background)."""
    if not 0.0 < min_overlap <= 1.0:
        raise ValueError(f"min_overlap must be in (0, 1], got {min_overlap}")

    labels: list[int] = []
    for win in window_ranges:
        ws, we = float(win[0]), float(win[1])
        hit = any(overlap_fraction(ws, we, ev.start_s, ev.end_s) >= min_overlap for ev in events)
        labels.append(1 if hit else 0)
    return labels
