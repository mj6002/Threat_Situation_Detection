#!/usr/bin/env python3
"""Run RiskPatternDetector on exported track JSON files or synthetic scenarios."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import yaml

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from tests.fixtures.make_tracks import all_scenarios

from threat_detection.detectors.harassment import RiskPatternDetector
from threat_detection.types import Segment


def _load_track_json(path: Path) -> dict[Any, list[tuple[float, float, float, float, float]]]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "tracks" in raw and isinstance(raw["tracks"], dict):
        raw = raw["tracks"]
    if not isinstance(raw, dict):
        raise TypeError(f"Expected dict mapping track_id -> points in {path}")
    parsed: dict[Any, list[tuple[float, float, float, float, float]]] = {}
    for tid, pts in raw.items():
        if not isinstance(pts, list):
            continue
        parsed[tid] = [tuple(float(v) for v in p[:5]) for p in pts if isinstance(p, (list, tuple)) and len(p) >= 5]
    return parsed


def _slice_tracks(
    tracks: dict[Any, list[tuple[float, float, float, float, float]]],
    start_s: float,
    end_s: float,
) -> dict[Any, list[tuple[float, float, float, float, float]]]:
    clipped: dict[Any, list[tuple[float, float, float, float, float]]] = {}
    for tid, pts in tracks.items():
        sub = [p for p in pts if start_s - 1e-6 <= p[0] <= end_s + 1e-6]
        if sub:
            clipped[tid] = sub
    return clipped


def _run_on_real_track_files(
    track_files: list[Path],
    detector: RiskPatternDetector,
    window_s: float,
    hop_s: float,
) -> None:
    for path in track_files:
        tracks = _load_track_json(path)
        all_t = [p[0] for pts in tracks.values() for p in pts]
        t_min = min(all_t) if all_t else 0.0
        t_max = max(all_t) if all_t else window_s
        print(f"\n=== {path.as_posix()} (tracks={len(tracks)}, span={t_min:.2f}..{t_max:.2f}s) ===")
        t0 = t_min
        step = max(hop_s, 0.25)
        while t0 <= t_max + 1e-6:
            t1 = t0 + window_s
            sub = _slice_tracks(tracks, t0, t1)
            seg = Segment(frames=[], timestamps=[t0, t1], tracks=sub)
            out = detector.predict(seg)
            print(
                f"  [{t0:5.2f}s..{t1:5.2f}s] score={out.score:.3f} conf={out.confidence:.3f} "
                f"rules={out.meta.get('rules_fired', [])} ids={out.meta.get('involved_ids', [])}"
            )
            if t1 >= t_max:
                break
            t0 += step


def _run_on_synthetic_scenarios(detector: RiskPatternDetector) -> None:
    print("No real track files found in data/processed/tracks/; running on synthetic fixture scenarios:\n")
    print(f"{'Scenario':<52} | {'Expected':<8} | {'Score':>6} | {'Conf':>6} | {'Rules Fired':<28} | {'IDs'}")
    print("-" * 120)
    for item in all_scenarios():
        seg = Segment(frames=[], timestamps=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0], tracks=item["tracks"])
        out = detector.predict(seg)
        rules = ",".join(out.meta.get("rules_fired", [])) or "-"
        ids = ",".join(str(x) for x in out.meta.get("involved_ids", [])) or "-"
        print(
            f"{item['label']:<52} | {item['expected']:<8} | {out.score:6.3f} | {out.confidence:6.3f} | "
            f"{rules:<28} | {ids}"
        )


def main(argv: list[str] | None = None) -> int:
    """Run RiskPatternDetector over exported tracks or synthetic fallback scenarios."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/default.yaml"), help="Path to YAML config")
    parser.add_argument(
        "--tracks-dir",
        type=Path,
        default=Path("data/processed/tracks"),
        help="Directory containing exported track JSON files",
    )
    parser.add_argument("--tracks-json", type=Path, default=None, help="Optional single track JSON file")
    parser.add_argument("--window", type=float, default=3.0, help="Segment duration in seconds (default: 3.0)")
    parser.add_argument("--hop", type=float, default=0.5, help="Sliding hop in seconds (default: 0.5)")
    args = parser.parse_args(argv)

    with args.config.open("r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh) or {}
    detector = RiskPatternDetector(cfg.get("harassment_risk"))

    if args.tracks_json is not None:
        if not args.tracks_json.exists():
            print(f"ERROR: Track JSON not found: {args.tracks_json}", file=sys.stderr)
            return 1
        _run_on_real_track_files([args.tracks_json], detector, args.window, args.hop)
        return 0

    track_files = sorted(args.tracks_dir.glob("*.json")) if args.tracks_dir.exists() else []
    if track_files:
        _run_on_real_track_files(track_files, detector, args.window, args.hop)
    else:
        _run_on_synthetic_scenarios(detector)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
