"""Unit tests for the risk-pattern detector and synthetic track fixtures."""
from __future__ import annotations

import math

import pytest

from tests.fixtures.make_tracks import (
    scenario_group_walking,
    scenario_no_tracks,
    scenario_passing,
    scenario_rapid_approach,
    scenario_retreat_follow,
    scenario_single_person,
    scenario_surrounding,
)
from threat_detection.detectors.harassment import (
    HarassmentRiskDetector,
    RiskPatternDetector,
    load_risk_pattern_config,
)
from threat_detection.types import DetectorOutput, Segment


def _seg(tracks: object, duration_s: float = 3.0) -> Segment:
    return Segment(frames=[], timestamps=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, duration_s], tracks=tracks)


def test_config_and_naming_conventions() -> None:
    """Detector uses output name 'harassment_risk' and UI label 'Risk-pattern'."""
    cfg = load_risk_pattern_config()
    assert "w_approach" in cfg
    assert "w_surrounding" in cfg
    assert "w_follow" in cfg
    det = RiskPatternDetector(cfg)
    assert det.name == "harassment_risk"
    assert det.ui_label == "Risk-pattern"
    assert HarassmentRiskDetector is RiskPatternDetector


def test_scenario_a_passing_is_low() -> None:
    """Two people walking past each other produce LOW risk."""
    det = RiskPatternDetector()
    out = det.predict(_seg(scenario_passing()))
    assert isinstance(out, DetectorOutput)
    assert out.name == "harassment_risk"
    assert out.score < 0.35
    assert out.confidence > 0.5
    assert out.meta["rules_fired"] == []


def test_scenario_b_rapid_approach_is_high() -> None:
    """Rapid closing approach ending close triggers rapid_approach HIGH risk."""
    det = RiskPatternDetector()
    out = det.predict(_seg(scenario_rapid_approach()))
    assert out.score >= 0.65
    assert out.confidence > 0.6
    assert "rapid_approach" in out.meta["rules_fired"]
    assert set(out.meta["involved_ids"]) == {1, 2}


def test_scenario_c_surrounding_is_high() -> None:
    """Three or more people encircling one person triggers surrounding HIGH risk."""
    det = RiskPatternDetector()
    out = det.predict(_seg(scenario_surrounding()))
    assert out.score >= 0.70
    assert "surrounding" in out.meta["rules_fired"]
    assert 1 in out.meta["involved_ids"]
    assert len(out.meta["involved_ids"]) >= 4


def test_scenario_d_retreat_and_follow_is_high() -> None:
    """One person retreating while another sustains following triggers retreat_and_follow HIGH."""
    det = RiskPatternDetector()
    out = det.predict(_seg(scenario_retreat_follow()))
    assert out.score >= 0.65
    assert "retreat_and_follow" in out.meta["rules_fired"]
    assert set(out.meta["involved_ids"]) == {1, 2}


def test_scenario_e_single_person_is_low() -> None:
    """A single person produces zero score without raising."""
    det = RiskPatternDetector()
    out = det.predict(_seg(scenario_single_person()))
    assert out.score == 0.0
    assert 0.0 < out.confidence <= 0.6
    assert out.meta["reason"] == "fewer than two tracks"


def test_scenario_f_no_tracks_is_low_with_zero_confidence() -> None:
    """None or empty tracks produce score 0.0 and confidence 0.0."""
    det = RiskPatternDetector()
    out_none = det.predict(_seg(None))
    assert out_none.score == 0.0
    assert out_none.confidence == 0.0
    assert out_none.meta["reason"] == "no tracks"

    out_empty = det.predict(_seg(scenario_no_tracks()))
    assert out_empty.score == 0.0
    assert out_empty.confidence == 0.0
    assert out_empty.meta["reason"] == "empty tracks"


def test_scenario_g_group_walking_false_alarm_guard() -> None:
    """Four people walking together in formation stay LOW across all three rules."""
    det = RiskPatternDetector()
    out = det.predict(_seg(scenario_group_walking()))
    assert out.score < 0.25
    assert out.meta["rules_fired"] == []


def test_scale_invariance() -> None:
    """Doubling coordinates and bounding-box heights leaves risk scores invariant."""
    det = RiskPatternDetector()
    out_1x = det.predict(_seg(scenario_rapid_approach(scale=1.0)))
    out_2x = det.predict(_seg(scenario_rapid_approach(scale=2.0)))
    assert out_1x.score == pytest.approx(out_2x.score, abs=1e-3)


def test_fragmented_tracks_lower_confidence() -> None:
    """Short fragmented tracks yield lower confidence than full continuous tracks."""
    det = RiskPatternDetector()
    full_out = det.predict(_seg(scenario_passing()))
    fragmented = {
        1: [(0.0, 100.0, 100.0, 150.0, 220.0), (0.1, 105.0, 100.0, 155.0, 220.0)],
        2: [(0.0, 300.0, 200.0, 350.0, 320.0), (0.1, 295.0, 200.0, 345.0, 320.0)],
    }
    frag_out = det.predict(_seg(fragmented))
    assert frag_out.confidence < full_out.confidence


def test_edge_cases_never_raise_or_emit_nan() -> None:
    """Malformed boxes, NaN coordinates, zero heights, and 1-point tracks return valid outputs."""
    det = RiskPatternDetector()
    weird_tracks = {
        1: [(0.2, 10.0, 10.0, 10.0, 10.0), (0.0, float("nan"), 10.0, 50.0, 120.0)],
        2: [(0.0, 50.0, 50.0, 100.0, 170.0)],
        3: "not_a_sequence",
    }
    out = det.predict(Segment(frames=[], timestamps=[], tracks=weird_tracks))
    assert isinstance(out, DetectorOutput)
    assert 0.0 <= out.score <= 1.0 and math.isfinite(out.score)
    assert 0.0 <= out.confidence <= 1.0 and math.isfinite(out.confidence)

