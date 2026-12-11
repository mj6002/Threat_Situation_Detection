"""Synthetic multi-person track generator in the shared contract format.

Contract format: ``{track_id: [(timestamp, x1, y1, x2, y2), ...]}``
"""
from __future__ import annotations

import math
from typing import Any

TrackPoint = tuple[float, float, float, float, float]
TrackDict = dict[int, list[TrackPoint]]

DEFAULT_BOX_W = 50.0
DEFAULT_BOX_H = 120.0
DEFAULT_FPS = 10.0
DEFAULT_DURATION_S = 3.0


def _make_box(
    cx: float,
    cy: float,
    w: float = DEFAULT_BOX_W,
    h: float = DEFAULT_BOX_H,
) -> tuple[float, float, float, float]:
    hw = 0.5 * w
    hh = 0.5 * h
    return (round(cx - hw, 2), round(cy - hh, 2), round(cx + hw, 2), round(cy + hh, 2))


def _timestamps(duration_s: float = DEFAULT_DURATION_S, fps: float = DEFAULT_FPS) -> list[float]:
    n_steps = max(2, round(duration_s * fps))
    dt = 1.0 / fps
    return [round(i * dt, 4) for i in range(n_steps)]


def scenario_passing(
    duration_s: float = DEFAULT_DURATION_S,
    fps: float = DEFAULT_FPS,
    scale: float = 1.0,
) -> TrackDict:
    """Scenario (a): two people walking past each other along parallel paths -> LOW."""
    times = _timestamps(duration_s, fps)
    n = len(times) - 1
    tracks: TrackDict = {1: [], 2: []}
    w = DEFAULT_BOX_W * scale
    h = DEFAULT_BOX_H * scale
    for i, t in enumerate(times):
        u = i / max(1, n)
        # Person 1 walks left-to-right; Person 2 walks right-to-left with 1.5H vertical separation.
        cx1 = (100.0 + 360.0 * u) * scale
        cy1 = 180.0 * scale
        cx2 = (460.0 - 360.0 * u) * scale
        cy2 = (180.0 + 1.5 * DEFAULT_BOX_H) * scale
        tracks[1].append((t, *_make_box(cx1, cy1, w, h)))
        tracks[2].append((t, *_make_box(cx2, cy2, w, h)))
    return tracks


def scenario_rapid_approach(
    duration_s: float = DEFAULT_DURATION_S,
    fps: float = DEFAULT_FPS,
    scale: float = 1.0,
) -> TrackDict:
    """Scenario (b): one person rapidly closing in on a stationary person -> HIGH."""
    times = _timestamps(duration_s, fps)
    n = len(times) - 1
    tracks: TrackDict = {1: [], 2: []}
    w = DEFAULT_BOX_W * scale
    h = DEFAULT_BOX_H * scale
    for i, t in enumerate(times):
        u = i / max(1, n)
        # Target (ID 1) stands stationary; ID 2 approaches fast from 3.0H away down to 0.45H.
        cx1 = 440.0 * scale
        cy1 = 240.0 * scale
        start_x = 440.0 - 3.0 * DEFAULT_BOX_H
        end_x = 440.0 - 0.45 * DEFAULT_BOX_H
        cx2 = (start_x + (end_x - start_x) * u) * scale
        cy2 = 240.0 * scale
        tracks[1].append((t, *_make_box(cx1, cy1, w, h)))
        tracks[2].append((t, *_make_box(cx2, cy2, w, h)))
    return tracks


def scenario_surrounding(
    duration_s: float = DEFAULT_DURATION_S,
    fps: float = DEFAULT_FPS,
    scale: float = 1.0,
) -> TrackDict:
    """Scenario (c): 4 people forming a 360-degree ring around 1 person -> HIGH."""
    times = _timestamps(duration_s, fps)
    n = len(times) - 1
    tracks: TrackDict = {1: [], 2: [], 3: [], 4: [], 5: []}
    w = DEFAULT_BOX_W * scale
    h = DEFAULT_BOX_H * scale
    angles = [0.0, 90.0, 180.0, 270.0]
    for i, t in enumerate(times):
        u = i / max(1, n)
        cx_center = 320.0 * scale
        cy_center = 240.0 * scale
        tracks[1].append((t, *_make_box(cx_center, cy_center, w, h)))
        radius = (1.6 - 0.5 * u) * DEFAULT_BOX_H * scale
        for idx, deg in enumerate(angles, start=2):
            rad = math.radians(deg + 5.0 * u)
            px = cx_center + radius * math.cos(rad)
            py = cy_center + radius * math.sin(rad)
            tracks[idx].append((t, *_make_box(px, py, w, h)))
    return tracks


def scenario_retreat_follow(
    duration_s: float = DEFAULT_DURATION_S,
    fps: float = DEFAULT_FPS,
    scale: float = 1.0,
) -> TrackDict:
    """Scenario (d): person 1 moves steadily away while person 2 follows behind -> HIGH."""
    times = _timestamps(duration_s, fps)
    n = len(times) - 1
    tracks: TrackDict = {1: [], 2: []}
    w = DEFAULT_BOX_W * scale
    h = DEFAULT_BOX_H * scale
    for i, t in enumerate(times):
        u = i / max(1, n)
        # Both travel right along the same line; distance gently stays ~1.5H -> 1.2H.
        cx1 = (240.0 + 220.0 * u) * scale
        cy1 = 240.0 * scale
        cx2 = (60.0 + 250.0 * u) * scale
        cy2 = 240.0 * scale
        tracks[1].append((t, *_make_box(cx1, cy1, w, h)))
        tracks[2].append((t, *_make_box(cx2, cy2, w, h)))
    return tracks


def scenario_single_person(
    duration_s: float = DEFAULT_DURATION_S,
    fps: float = DEFAULT_FPS,
    scale: float = 1.0,
) -> TrackDict:
    """Scenario (e): one person walking alone -> LOW."""
    times = _timestamps(duration_s, fps)
    n = len(times) - 1
    tracks: TrackDict = {1: []}
    w = DEFAULT_BOX_W * scale
    h = DEFAULT_BOX_H * scale
    for i, t in enumerate(times):
        u = i / max(1, n)
        cx = (150.0 + 180.0 * u) * scale
        cy = 240.0 * scale
        tracks[1].append((t, *_make_box(cx, cy, w, h)))
    return tracks


def scenario_no_tracks() -> TrackDict:
    """Scenario (f): empty track dictionary -> LOW with low confidence."""
    return {}


def scenario_group_walking(
    duration_s: float = DEFAULT_DURATION_S,
    fps: float = DEFAULT_FPS,
    scale: float = 1.0,
) -> TrackDict:
    """Scenario (g): 4 people walking abreast in a cohesive group -> LOW (false-alarm guard)."""
    times = _timestamps(duration_s, fps)
    n = len(times) - 1
    # Arrange 4 people abreast with slight stagger moving at identical velocity.
    offsets = [
        (0.0, -1.65 * DEFAULT_BOX_H),
        (0.12 * DEFAULT_BOX_H, -0.55 * DEFAULT_BOX_H),
        (-0.12 * DEFAULT_BOX_H, 0.55 * DEFAULT_BOX_H),
        (0.08 * DEFAULT_BOX_H, 1.65 * DEFAULT_BOX_H),
    ]
    tracks: TrackDict = {idx: [] for idx in range(1, len(offsets) + 1)}
    w = DEFAULT_BOX_W * scale
    h = DEFAULT_BOX_H * scale
    for i, t in enumerate(times):
        u = i / max(1, n)
        base_x = 180.0 + 210.0 * u
        base_y = 240.0
        for idx, (ox, oy) in enumerate(offsets, start=1):
            cx = (base_x + ox) * scale
            cy = (base_y + oy) * scale
            tracks[idx].append((t, *_make_box(cx, cy, w, h)))
    return tracks


def all_scenarios(
    duration_s: float = DEFAULT_DURATION_S,
    fps: float = DEFAULT_FPS,
    scale: float = 1.0,
) -> list[dict[str, Any]]:
    """Return ordered metadata and track dicts for all 7 scripted scenarios."""
    return [
        {
            "key": "passing",
            "label": "(a) Two people walking past each other",
            "expected": "LOW",
            "tracks": scenario_passing(duration_s, fps, scale),
        },
        {
            "key": "rapid_approach",
            "label": "(b) One person rapidly approaching another",
            "expected": "HIGH",
            "tracks": scenario_rapid_approach(duration_s, fps, scale),
        },
        {
            "key": "surrounding",
            "label": "(c) Three+ people forming a ring around one",
            "expected": "HIGH",
            "tracks": scenario_surrounding(duration_s, fps, scale),
        },
        {
            "key": "retreat_follow",
            "label": "(d) One person moving away while another follows",
            "expected": "HIGH",
            "tracks": scenario_retreat_follow(duration_s, fps, scale),
        },
        {
            "key": "single_person",
            "label": "(e) Single person walking alone",
            "expected": "LOW",
            "tracks": scenario_single_person(duration_s, fps, scale),
        },
        {
            "key": "no_tracks",
            "label": "(f) No tracks present",
            "expected": "LOW",
            "tracks": scenario_no_tracks(),
        },
        {
            "key": "group_walking",
            "label": "(g) Four people walking together (false-alarm guard)",
            "expected": "LOW",
            "tracks": scenario_group_walking(duration_s, fps, scale),
        },
    ]
