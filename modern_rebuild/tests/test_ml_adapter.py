from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pytest

from ldw_modern.control_state import measurement_from_detection
from ldw_modern.evaluation_metrics import evaluate_frame
from ldw_modern.profile_schema import ExpectedGeometry, LaneAnchors, load_profile


MODERN_ROOT = Path(__file__).resolve().parents[1]
TRUE_LEFT = LaneAnchors(bottom_x=220, mid_x=307, top_x=393)
TRUE_RIGHT = LaneAnchors(bottom_x=740, mid_x=653, top_x=567)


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


def points_at_golden_y(profile, anchors: LaneAnchors) -> tuple[tuple[float, float], ...]:
    y_anchors = profile.golden_evaluation.y_anchors_normalized
    height = profile.resolution.height
    return (
        (anchors.bottom_x, y_anchors["bottom"] * height),
        (anchors.mid_x, y_anchors["mid"] * height),
        (anchors.top_x, y_anchors["top"] * height),
    )


def test_ml_adapter_imports_without_runtime_ml_dependencies() -> None:
    before = set(sys.modules)

    import ldw_modern.ml_adapter  # noqa: F401

    imported = set(sys.modules) - before
    assert "torch" not in imported
    assert "onnxruntime" not in imported


def test_prediction_points_convert_to_detected_lanes_at_profile_y_anchors() -> None:
    from ldw_modern.ml_adapter import LanePointPrediction, LanePrediction, prediction_to_detection

    profile = synthetic_profile()
    prediction = LanePrediction(
        left=LanePointPrediction(points=points_at_golden_y(profile, TRUE_LEFT), confidence=0.91),
        right=LanePointPrediction(points=points_at_golden_y(profile, TRUE_RIGHT), confidence=0.82),
    )

    result = prediction_to_detection(prediction, profile, frame_index=7)

    assert result.frame_index == 7
    assert result.raw_segments == ()
    assert result.left_lane.source == "detected"
    assert result.right_lane.source == "detected"
    assert result.left_lane.anchors == pytest.approx(TRUE_LEFT)
    assert result.right_lane.anchors == pytest.approx(TRUE_RIGHT)
    assert result.left_lane.confidence == pytest.approx(0.91)
    assert result.right_lane.confidence == pytest.approx(0.82)
    assert result.fallback_used is False
    assert result.metrics.detected_only_both_lane_pass is True
    assert result.metrics.usable_state_pass is True
    assert result.metrics.fallback_rate_frame == 0


def test_missing_prediction_side_becomes_missing_without_fallback_estimate() -> None:
    from ldw_modern.ml_adapter import LanePointPrediction, LanePrediction, prediction_to_detection

    result = prediction_to_detection(
        LanePrediction(
            left=None,
            right=LanePointPrediction(
                points=points_at_golden_y(synthetic_profile(), TRUE_RIGHT),
                confidence=0.82,
            ),
        ),
        synthetic_profile(),
    )

    assert result.left_lane.source == "missing"
    assert result.left_lane.anchors is None
    assert result.right_lane.source == "detected"
    assert result.fallback_used is False
    assert result.metrics.detected_only_both_lane_pass is False
    assert result.metrics.usable_state_pass is False
    assert result.metrics.fallback_rate_frame == 0


def test_adapter_result_is_accepted_by_control_and_evaluation() -> None:
    from ldw_modern.ml_adapter import LanePointPrediction, LanePrediction, prediction_to_detection

    profile = synthetic_profile()
    result = prediction_to_detection(
        LanePrediction(
            left=LanePointPrediction(points=points_at_golden_y(profile, TRUE_LEFT), confidence=0.91),
            right=LanePointPrediction(points=points_at_golden_y(profile, TRUE_RIGHT), confidence=0.82),
        ),
        profile,
        frame_index=0,
        processing_ms=3.5,
    )

    measurement = measurement_from_detection(result, profile)
    kpi = evaluate_frame(result, profile.golden_frames[0], profile)

    assert measurement is not None
    assert measurement.center_x == pytest.approx(480.0)
    assert measurement.measurement_confidence == pytest.approx(0.82)
    assert kpi.detected_only_both_lane_pass is True
    assert kpi.usable_state_pass is True
    assert kpi.fallback_used is False
    assert kpi.processing_ms == pytest.approx(3.5)
