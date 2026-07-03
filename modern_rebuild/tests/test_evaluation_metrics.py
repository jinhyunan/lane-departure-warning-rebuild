from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from ldw_modern.control_state import LaneControlState, ScalarState
from ldw_modern.evaluation_metrics import FrameKpi, aggregate_kpis, evaluate_frame
from ldw_modern.profile_schema import ExpectedGeometry, GoldenFrame, LaneAnchors, load_profile
from ldw_modern.segment_detector import DetectionMetrics, DetectionResult, LaneFit


MODERN_ROOT = Path(__file__).resolve().parents[1]
TRUE_LEFT = LaneAnchors(bottom_x=220, mid_x=307, top_x=393)
TRUE_RIGHT = LaneAnchors(bottom_x=740, mid_x=653, top_x=567)
BAD_RIGHT = LaneAnchors(bottom_x=890, mid_x=730, top_x=570)


def synthetic_profile():
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")
    golden = replace(
        profile.golden_frames[0],
        frame_index=0,
        scene_tags=("clear_lane_visible",),
        left_lane=TRUE_LEFT,
        right_lane=TRUE_RIGHT,
    )
    return replace(
        profile,
        expected_geometry=ExpectedGeometry((500, 540), (230, 250)),
        golden_frames=(golden,),
    )


def lane(side: str, source: str, anchors: LaneAnchors, confidence: float = 0.8) -> LaneFit:
    return LaneFit(side=side, source=source, anchors=anchors, confidence=confidence)


def result(left: LaneFit, right: LaneFit, frame_index: int = 0, ms: float = 10.0) -> DetectionResult:
    return DetectionResult(
        frame_index=frame_index,
        raw_segments=(),
        left_lane=left,
        right_lane=right,
        fallback_used=left.source == "estimated" or right.source == "estimated",
        processing_ms=ms,
        metrics=DetectionMetrics.from_lanes(left, right),
    )


def golden(profile, tags: tuple[str, ...] = ("clear_lane_visible",)) -> GoldenFrame:
    return replace(profile.golden_frames[0], scene_tags=tags)


def test_evaluate_frame_separates_detected_and_usable_passes() -> None:
    profile = synthetic_profile()
    detected = evaluate_frame(
        result(lane("left", "detected", TRUE_LEFT), lane("right", "detected", TRUE_RIGHT)),
        golden(profile),
        profile,
    )
    fallback = evaluate_frame(
        result(lane("left", "estimated", TRUE_LEFT, 0.45), lane("right", "detected", TRUE_RIGHT)),
        golden(profile),
        profile,
    )

    assert detected.detected_only_both_lane_pass is True
    assert detected.usable_state_pass is True
    assert fallback.detected_only_both_lane_pass is False
    assert fallback.usable_state_pass is True


def test_evaluate_frame_flags_distractor_failure_and_wrong_high_confidence() -> None:
    profile = synthetic_profile()
    kpi = evaluate_frame(
        result(lane("left", "detected", TRUE_LEFT), lane("right", "detected", BAD_RIGHT, 0.95)),
        golden(profile, tags=("right_road_edge_distractor",)),
        profile,
    )

    assert kpi.distractor_rejection_pass is False
    assert kpi.distractor_failure is True
    assert kpi.wrong_high_confidence is True


def test_aggregate_kpis_computes_detection_control_and_latency_summary() -> None:
    frames = [
        FrameKpi("sample", 0, "uniform", "strict_pass", "strict_pass", True, True, True, None, False, False, False, 10.0, 480.0, 0.80, 0.0, 0.0),
        FrameKpi("sample", 1, "case_focused", "strict_pass", "strict_pass", True, True, True, True, False, False, False, 20.0, 482.0, 0.80, 2.0, 0.01),
        FrameKpi("sample", 2, "uniform", "strict_pass", "strict_pass", False, True, True, None, False, False, True, 30.0, 486.0, 0.80, 6.0, 0.03, 0.35),
        FrameKpi("sample", 3, "uniform", "strict_pass", "fail", False, False, False, None, False, True, False, 40.0, 490.0, 0.30, 10.0, 0.05),
    ]

    summary = aggregate_kpis(run_id=7, sample_id="sample", detector_name="modern", frames=frames)

    assert summary.metrics["golden_both_lane_detected_pass_rate"] == pytest.approx(0.50)
    assert summary.metrics["usable_lane_state_pass_rate"] == pytest.approx(0.75)
    assert summary.metrics["distractor_rejection_rate"] == pytest.approx(1.00)
    assert summary.metrics["fallback_rate"] == pytest.approx(0.25)
    assert summary.metrics["wrong_high_confidence_count"] == pytest.approx(1)
    assert summary.metrics["usable_low_measurement_count"] == pytest.approx(1)
    assert summary.metrics["state_dropout_count"] == pytest.approx(1)
    assert summary.metrics["lane_center_error_mean"] == pytest.approx(4.5)
    assert summary.metrics["heading_error_mean"] == pytest.approx(0.0225)
    assert summary.metrics["lane_center_jitter"] == pytest.approx(10 / 3)
    assert summary.metrics["p95_processing_ms"] == pytest.approx(40.0)


def test_evaluate_frame_uses_control_state_for_center_and_dropout() -> None:
    profile = synthetic_profile()
    state = LaneControlState(
        frame_index=0,
        center=ScalarState(value=480.0, velocity=0.0),
        heading=ScalarState(value=0.0, velocity=0.0),
        confidence=0.35,
        residual=None,
        measurement_used=False,
        fallback_used=False,
    )

    kpi = evaluate_frame(
        result(lane("left", "detected", TRUE_LEFT), lane("right", "detected", TRUE_RIGHT)),
        golden(profile),
        profile,
        state=state,
    )

    assert kpi.lane_center_x == pytest.approx(480.0)
    assert kpi.state_confidence == pytest.approx(0.35)
    assert kpi.lane_center_error == pytest.approx(0.0)
    assert kpi.heading_error == pytest.approx(0.0)
