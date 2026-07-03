from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from ldw_modern.profile_schema import SampleProfile


WarningState = Literal["normal", "caution", "warning", "unknown"]


@dataclass(frozen=True)
class AlphaBetaConfig:
    alpha: float = 0.55
    beta: float = 0.12
    velocity_decay: float = 0.85
    heading_scale: float = 0.20


@dataclass(frozen=True)
class ConfidenceConfig:
    initial_confidence: float = 0.50
    recovery_rate: float = 0.08
    medium_residual_penalty: float = 0.03
    inconsistency_penalty: float = 0.15
    fallback_penalty: float = 0.08
    dropout_penalty: float = 0.12
    low_threshold: float = 0.40
    high_threshold: float = 0.70


@dataclass(frozen=True)
class LaneMeasurement:
    frame_index: int
    center_x: float
    heading_proxy: float
    lane_half_width_px: float
    measurement_confidence: float
    fallback_used: bool


@dataclass(frozen=True)
class ScalarState:
    value: float
    velocity: float


@dataclass(frozen=True)
class LaneControlState:
    frame_index: int
    center: ScalarState
    heading: ScalarState
    confidence: float
    residual: float | None
    measurement_used: bool
    fallback_used: bool


@dataclass(frozen=True)
class WarningConfig:
    unknown_confidence_threshold: float = 0.40
    caution_risk_threshold: float = 0.40
    warning_risk_threshold: float = 0.70
    warning_consecutive_frames: int = 2
    center_weight: float = 0.50
    heading_weight: float = 0.30
    low_confidence_weight: float = 0.20
    heading_risk_scale: float = 0.20


@dataclass(frozen=True)
class WarningDecision:
    frame_index: int
    risk_score: float
    warning_state: WarningState
    consecutive_high_risk_frames: int


def measurement_from_detection(
    result: Any,
    profile: SampleProfile,
) -> LaneMeasurement | None:
    left = result.left_lane
    right = result.right_lane
    if not _usable_lane(left) or not _usable_lane(right):
        return None
    assert left.anchors is not None
    assert right.anchors is not None

    height = profile.resolution.height
    anchors = profile.golden_evaluation.y_anchors_normalized
    bottom_y = anchors["bottom"] * height
    top_y = anchors["top"] * height
    center_bottom = (left.anchors.bottom_x + right.anchors.bottom_x) / 2.0
    center_top = (left.anchors.top_x + right.anchors.top_x) / 2.0
    heading_proxy = (center_top - center_bottom) / (bottom_y - top_y)
    confidence = min(left.confidence, right.confidence)
    fallback_used = left.source == "estimated" or right.source == "estimated"
    return LaneMeasurement(
        frame_index=result.frame_index,
        center_x=center_bottom,
        heading_proxy=heading_proxy,
        lane_half_width_px=(right.anchors.bottom_x - left.anchors.bottom_x) / 2.0,
        measurement_confidence=confidence,
        fallback_used=fallback_used,
    )


def predict_scalar(state: ScalarState, dt: float) -> ScalarState:
    return ScalarState(value=state.value + state.velocity * dt, velocity=state.velocity)


def update_scalar(
    predicted: ScalarState,
    measurement: float,
    dt: float,
    config: AlphaBetaConfig,
) -> ScalarState:
    residual = measurement - predicted.value
    return ScalarState(
        value=predicted.value + config.alpha * residual,
        velocity=predicted.velocity + config.beta * residual / dt,
    )


def update_lane_state(
    previous: LaneControlState | None,
    measurement: LaneMeasurement | None,
    dt: float,
    confidence_config: ConfidenceConfig = ConfidenceConfig(),
    filter_config: AlphaBetaConfig = AlphaBetaConfig(),
) -> LaneControlState:
    if previous is None:
        if measurement is None:
            center = ScalarState(0.0, 0.0)
            heading = ScalarState(0.0, 0.0)
            confidence = update_confidence(
                confidence_config.initial_confidence,
                measurement_exists=False,
                residual=None,
                fallback_used=False,
                config=confidence_config,
            )
            return LaneControlState(
                frame_index=0,
                center=center,
                heading=heading,
                confidence=confidence,
                residual=None,
                measurement_used=False,
                fallback_used=False,
            )
        return LaneControlState(
            frame_index=measurement.frame_index,
            center=ScalarState(measurement.center_x, 0.0),
            heading=ScalarState(measurement.heading_proxy, 0.0),
            confidence=update_confidence(
                confidence_config.initial_confidence,
                measurement_exists=True,
                residual=0.0,
                fallback_used=measurement.fallback_used,
                config=confidence_config,
            ),
            residual=0.0,
            measurement_used=True,
            fallback_used=measurement.fallback_used,
        )

    predicted_center = predict_scalar(previous.center, dt)
    predicted_heading = predict_scalar(previous.heading, dt)
    if measurement is None:
        confidence = update_confidence(
            previous.confidence,
            measurement_exists=False,
            residual=None,
            fallback_used=False,
            config=confidence_config,
        )
        return LaneControlState(
            frame_index=previous.frame_index + 1,
            center=ScalarState(
                predicted_center.value,
                predicted_center.velocity * filter_config.velocity_decay,
            ),
            heading=ScalarState(
                predicted_heading.value,
                predicted_heading.velocity * filter_config.velocity_decay,
            ),
            confidence=confidence,
            residual=None,
            measurement_used=False,
            fallback_used=False,
        )

    residual = state_residual(
        measurement,
        predicted_center_x=predicted_center.value,
        predicted_heading_proxy=predicted_heading.value,
        heading_scale=filter_config.heading_scale,
    )
    return LaneControlState(
        frame_index=measurement.frame_index,
        center=update_scalar(predicted_center, measurement.center_x, dt, filter_config),
        heading=update_scalar(predicted_heading, measurement.heading_proxy, dt, filter_config),
        confidence=update_confidence(
            previous.confidence,
            measurement_exists=True,
            residual=residual,
            fallback_used=measurement.fallback_used,
            config=confidence_config,
        ),
        residual=residual,
        measurement_used=True,
        fallback_used=measurement.fallback_used,
    )


def state_residual(
    measurement: LaneMeasurement,
    predicted_center_x: float,
    predicted_heading_proxy: float,
    heading_scale: float = AlphaBetaConfig.heading_scale,
) -> float:
    center_residual = abs(measurement.center_x - predicted_center_x) / max(
        measurement.lane_half_width_px,
        1.0,
    )
    heading_residual = abs(measurement.heading_proxy - predicted_heading_proxy) / heading_scale
    return 0.70 * center_residual + 0.30 * heading_residual


def update_confidence(
    previous_confidence: float,
    *,
    measurement_exists: bool,
    residual: float | None,
    fallback_used: bool,
    config: ConfidenceConfig,
) -> float:
    confidence = previous_confidence
    if not measurement_exists:
        confidence -= config.dropout_penalty
        return _clamp(confidence)

    assert residual is not None
    if residual < 0.30:
        confidence += config.recovery_rate
    elif residual < 0.70:
        confidence -= config.medium_residual_penalty
    else:
        confidence -= config.inconsistency_penalty

    if fallback_used:
        confidence -= config.fallback_penalty
    return _clamp(confidence)


def risk_score(
    state: LaneControlState,
    profile: SampleProfile,
    config: WarningConfig = WarningConfig(),
) -> float:
    center_x = profile.resolution.width / 2.0
    lane_half_width = _profile_lane_half_width(profile)
    normalized_center_offset = min(abs(state.center.value - center_x) / lane_half_width, 1.0)
    normalized_heading_risk = min(abs(state.heading.value) / config.heading_risk_scale, 1.0)
    low_confidence_risk = 1.0 - state.confidence
    return (
        config.center_weight * normalized_center_offset
        + config.heading_weight * normalized_heading_risk
        + config.low_confidence_weight * low_confidence_risk
    )


def update_warning_state(
    state: LaneControlState,
    previous: WarningDecision | None,
    profile: SampleProfile,
    config: WarningConfig = WarningConfig(),
) -> WarningDecision:
    risk = risk_score(state, profile, config)
    if state.confidence < config.unknown_confidence_threshold:
        return WarningDecision(
            frame_index=state.frame_index,
            risk_score=risk,
            warning_state="unknown",
            consecutive_high_risk_frames=0,
        )
    if risk < config.caution_risk_threshold:
        return WarningDecision(
            frame_index=state.frame_index,
            risk_score=risk,
            warning_state="normal",
            consecutive_high_risk_frames=0,
        )

    consecutive = 0
    if risk >= config.warning_risk_threshold:
        consecutive = (previous.consecutive_high_risk_frames if previous else 0) + 1
    state_name: WarningState = (
        "warning" if consecutive >= config.warning_consecutive_frames else "caution"
    )
    return WarningDecision(
        frame_index=state.frame_index,
        risk_score=risk,
        warning_state=state_name,
        consecutive_high_risk_frames=consecutive,
    )


def _usable_lane(lane: Any) -> bool:
    return lane.source in {"detected", "estimated"} and lane.anchors is not None


def _profile_lane_half_width(profile: SampleProfile) -> float:
    min_width, max_width = profile.expected_geometry.lane_width_bottom_px_range
    return (min_width + max_width) / 4.0


def _clamp(value: float) -> float:
    return max(0.0, min(value, 1.0))
