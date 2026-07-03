from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias

from ldw_modern.geometry import fit_line_from_points
from ldw_modern.lane_scoring import LaneSide
from ldw_modern.profile_schema import LaneAnchors, SampleProfile
from ldw_modern.segment_detector import DetectionMetrics, DetectionResult, LaneFit


LanePoint: TypeAlias = tuple[float, float]


@dataclass(frozen=True)
class LanePointPrediction:
    points: tuple[LanePoint, ...]
    confidence: float


@dataclass(frozen=True)
class LanePrediction:
    left: LanePointPrediction | None = None
    right: LanePointPrediction | None = None


def prediction_to_detection(
    prediction: LanePrediction,
    profile: SampleProfile,
    *,
    frame_index: int = 0,
    processing_ms: float = 0.0,
) -> DetectionResult:
    left = _lane_fit("left", prediction.left, profile)
    right = _lane_fit("right", prediction.right, profile)
    metrics = DetectionMetrics.from_lanes(left, right)
    return DetectionResult(
        frame_index=frame_index,
        raw_segments=(),
        left_lane=left,
        right_lane=right,
        fallback_used=metrics.fallback_rate_frame == 1,
        processing_ms=processing_ms,
        metrics=metrics,
    )


def _lane_fit(
    side: LaneSide,
    prediction: LanePointPrediction | None,
    profile: SampleProfile,
) -> LaneFit:
    if prediction is None:
        return LaneFit(side=side, source="missing")
    line = fit_line_from_points(prediction.points)
    anchors = _anchors_for_points(prediction.points, profile)
    return LaneFit(
        side=side,
        source="detected",
        anchors=anchors,
        line=line,
        confidence=_clamp_confidence(prediction.confidence),
        score=_clamp_confidence(prediction.confidence),
    )


def _anchors_for_points(points: tuple[LanePoint, ...], profile: SampleProfile) -> LaneAnchors:
    height = profile.resolution.height
    y_anchors = profile.golden_evaluation.y_anchors_normalized
    return LaneAnchors(
        bottom_x=_x_at_y(points, y_anchors["bottom"] * height),
        mid_x=_x_at_y(points, y_anchors["mid"] * height),
        top_x=_x_at_y(points, y_anchors["top"] * height),
    )


def _x_at_y(points: tuple[LanePoint, ...], target_y: float) -> float:
    if len(points) < 2:
        raise ValueError("at least two points are required to sample lane anchors")

    by_y = tuple(sorted(points, key=lambda point: point[1]))
    for x_value, y_value in by_y:
        if abs(y_value - target_y) < 1e-9:
            return x_value

    lower = by_y[0]
    upper = by_y[-1]
    for first, second in zip(by_y, by_y[1:]):
        first_y = first[1]
        second_y = second[1]
        if first_y <= target_y <= second_y:
            lower = first
            upper = second
            break
    else:
        if target_y < by_y[0][1]:
            lower, upper = by_y[0], by_y[1]
        else:
            lower, upper = by_y[-2], by_y[-1]

    if abs(upper[1] - lower[1]) < 1e-9:
        return (lower[0] + upper[0]) / 2.0
    ratio = (target_y - lower[1]) / (upper[1] - lower[1])
    return lower[0] + ratio * (upper[0] - lower[0])


def _clamp_confidence(confidence: float) -> float:
    return max(0.0, min(confidence, 1.0))
