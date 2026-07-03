from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from ldw_modern.control_state import (
    AlphaBetaConfig,
    ConfidenceConfig,
    LaneControlState,
    LaneMeasurement,
    ScalarState,
    WarningConfig,
    risk_score,
    measurement_from_detection,
    predict_scalar,
    state_residual,
    update_confidence,
    update_lane_state,
    update_scalar,
    update_warning_state,
)
from ldw_modern.profile_schema import ExpectedGeometry, LaneAnchors, load_profile
from ldw_modern.segment_detector import DetectionMetrics, DetectionResult, LaneFit


MODERN_ROOT = Path(__file__).resolve().parents[1]
TRUE_LEFT = LaneAnchors(bottom_x=220, mid_x=307, top_x=393)
TRUE_RIGHT = LaneAnchors(bottom_x=740, mid_x=653, top_x=567)


def synthetic_profile():
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")
    return replace(
        profile,
        expected_geometry=ExpectedGeometry(
            lane_width_bottom_px_range=(500, 540),
            vanishing_y_px_range=(230, 250),
        ),
    )


def detection_result(left: LaneFit, right: LaneFit, frame_index: int = 0) -> DetectionResult:
    return DetectionResult(
        frame_index=frame_index,
        raw_segments=(),
        left_lane=left,
        right_lane=right,
        fallback_used=left.source == "estimated" or right.source == "estimated",
        processing_ms=12.0,
        metrics=DetectionMetrics.from_lanes(left, right),
    )


def lane(side: str, source: str, anchors: LaneAnchors, confidence: float = 0.8) -> LaneFit:
    return LaneFit(side=side, source=source, anchors=anchors, confidence=confidence)


def test_measurement_from_detection_computes_center_and_heading_proxy() -> None:
    result = detection_result(lane("left", "detected", TRUE_LEFT), lane("right", "detected", TRUE_RIGHT))

    measurement = measurement_from_detection(result, synthetic_profile())

    assert measurement is not None
    assert measurement.center_x == pytest.approx(480.0)
    assert measurement.heading_proxy == pytest.approx(0.0)
    assert measurement.lane_half_width_px == pytest.approx(260.0)
    assert measurement.measurement_confidence == pytest.approx(0.8)
    assert measurement.fallback_used is False


def test_measurement_from_detection_marks_estimated_lane_as_fallback() -> None:
    result = detection_result(lane("left", "estimated", TRUE_LEFT, 0.45), lane("right", "detected", TRUE_RIGHT))

    measurement = measurement_from_detection(result, synthetic_profile())

    assert measurement is not None
    assert measurement.fallback_used is True
    assert measurement.measurement_confidence == pytest.approx(0.45)


def test_measurement_from_detection_returns_none_when_lane_missing() -> None:
    result = detection_result(
        LaneFit(side="left", source="missing"),
        lane("right", "detected", TRUE_RIGHT),
    )

    assert measurement_from_detection(result, synthetic_profile()) is None


def test_alpha_beta_update_applies_center_equations() -> None:
    predicted = predict_scalar(ScalarState(value=480.0, velocity=12.0), dt=0.1)
    updated = update_scalar(predicted, measurement=485.0, dt=0.1, config=AlphaBetaConfig())

    assert predicted.value == pytest.approx(481.2)
    assert updated.value == pytest.approx(483.29)
    assert updated.velocity == pytest.approx(16.56)


def test_alpha_beta_update_applies_heading_proxy_equations() -> None:
    predicted = predict_scalar(ScalarState(value=0.020, velocity=-0.010), dt=0.1)
    updated = update_scalar(predicted, measurement=0.016, dt=0.1, config=AlphaBetaConfig())

    assert predicted.value == pytest.approx(0.019)
    assert updated.value == pytest.approx(0.01735)
    assert updated.velocity == pytest.approx(-0.0136)


def test_missing_measurement_predicts_and_decays_velocity() -> None:
    previous = LaneControlState(
        frame_index=0,
        center=ScalarState(value=480.0, velocity=10.0),
        heading=ScalarState(value=0.02, velocity=0.01),
        confidence=0.50,
        residual=None,
        measurement_used=True,
        fallback_used=False,
    )

    state = update_lane_state(previous, measurement=None, dt=0.1)

    assert state.center.value == pytest.approx(481.0)
    assert state.center.velocity == pytest.approx(8.5)
    assert state.heading.value == pytest.approx(0.021)
    assert state.heading.velocity == pytest.approx(0.0085)
    assert state.confidence == pytest.approx(0.38)
    assert state.measurement_used is False


def test_state_residual_weights_center_70_heading_30() -> None:
    measurement = LaneMeasurement(
        frame_index=1,
        center_x=490.0,
        heading_proxy=0.05,
        lane_half_width_px=250.0,
        measurement_confidence=0.8,
        fallback_used=False,
    )

    residual = state_residual(measurement, predicted_center_x=480.0, predicted_heading_proxy=0.01)

    assert residual == pytest.approx(0.70 * (10.0 / 250.0) + 0.30 * (0.04 / 0.20))


@pytest.mark.parametrize(
    ("previous", "measurement_exists", "residual", "fallback_used", "expected"),
    [
        (0.50, True, 0.299, False, 0.58),
        (0.50, True, 0.299, True, 0.50),
        (0.50, False, None, False, 0.38),
        (0.50, True, 0.700, False, 0.35),
        (0.96, True, 0.100, False, 1.00),
        (0.05, False, None, False, 0.00),
    ],
)
def test_confidence_accumulator_transitions(
    previous: float,
    measurement_exists: bool,
    residual: float | None,
    fallback_used: bool,
    expected: float,
) -> None:
    assert update_confidence(
        previous,
        measurement_exists=measurement_exists,
        residual=residual,
        fallback_used=fallback_used,
        config=ConfidenceConfig(),
    ) == pytest.approx(expected)


def test_warning_state_transitions_with_two_frame_gate() -> None:
    config = WarningConfig()
    profile = synthetic_profile()
    high_risk = LaneControlState(
        frame_index=10,
        center=ScalarState(value=714.0, velocity=0.0),
        heading=ScalarState(value=0.14, velocity=0.0),
        confidence=0.70,
        residual=0.1,
        measurement_used=True,
        fallback_used=False,
    )

    assert risk_score(high_risk, profile, config) == pytest.approx(0.72)
    first = update_warning_state(high_risk, previous=None, profile=profile, config=config)
    second = update_warning_state(
        replace(high_risk, frame_index=11, center=ScalarState(value=724.0, velocity=0.0)),
        previous=first,
        profile=profile,
        config=config,
    )
    normal = update_warning_state(
        replace(high_risk, frame_index=12, center=ScalarState(value=480.0, velocity=0.0), heading=ScalarState(value=0.02, velocity=0.0)),
        previous=second,
        profile=profile,
        config=config,
    )
    unknown = update_warning_state(
        replace(high_risk, frame_index=13, center=ScalarState(value=480.0, velocity=0.0), confidence=0.39),
        previous=normal,
        profile=profile,
        config=config,
    )

    assert first.warning_state == "caution"
    assert first.consecutive_high_risk_frames == 1
    assert second.warning_state == "warning"
    assert second.consecutive_high_risk_frames == 2
    assert normal.warning_state == "normal"
    assert normal.consecutive_high_risk_frames == 0
    assert unknown.warning_state == "unknown"
