from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

from ldw_modern.control_state import LaneControlState
from ldw_modern.golden_schema import GoldenPass, classify_lane_fit
from ldw_modern.profile_schema import GoldenFrame, LaneAnchors, SampleProfile


PASS_LEVELS = {"strict_pass", "usable_pass"}


@dataclass(frozen=True)
class FrameKpi:
    sample_id: str
    frame_index: int
    sampling_type: str
    left_pass: GoldenPass
    right_pass: GoldenPass
    detected_only_both_lane_pass: bool
    usable_state_pass: bool
    right_lane_pass: bool
    distractor_rejection_pass: bool | None
    distractor_failure: bool
    wrong_high_confidence: bool
    fallback_used: bool
    processing_ms: float
    lane_center_x: float | None = None
    state_confidence: float | None = None
    lane_center_error: float | None = None
    heading_error: float | None = None
    measurement_confidence: float | None = None


@dataclass(frozen=True)
class EvaluationSummary:
    run_id: int
    sample_id: str
    detector_name: str
    metrics: dict[str, float]


ControlFrameKpi = FrameKpi


def evaluate_frame(
    result: Any,
    golden: GoldenFrame,
    profile: SampleProfile,
    state: LaneControlState | None = None,
) -> FrameKpi:
    left_pass = _classify_lane(result.left_lane, golden.left_lane, profile)
    right_pass = _classify_lane(result.right_lane, golden.right_lane, profile)
    left_geometry_ok = left_pass in PASS_LEVELS
    right_geometry_ok = right_pass in PASS_LEVELS
    detected_only = (
        result.left_lane.source == "detected"
        and result.right_lane.source == "detected"
        and left_geometry_ok
        and right_geometry_ok
    )
    usable_state = (
        result.left_lane.source in {"detected", "estimated"}
        and result.right_lane.source in {"detected", "estimated"}
        and left_geometry_ok
        and right_geometry_ok
    )
    right_lane_pass = result.right_lane.source == "detected" and right_geometry_ok
    distractor_tagged = "right_road_edge_distractor" in golden.scene_tags
    distractor_rejection = right_geometry_ok if distractor_tagged else None
    distractor_failure = (
        distractor_tagged
        and not right_geometry_ok
        and result.right_lane.source == "detected"
        and result.right_lane.confidence >= 0.70
    )
    wrong_high_confidence = _wrong_high_confidence(result.left_lane, left_geometry_ok) or (
        _wrong_high_confidence(result.right_lane, right_geometry_ok)
    )
    return FrameKpi(
        sample_id=profile.sample_id,
        frame_index=result.frame_index,
        sampling_type=golden.sampling_type,
        left_pass=left_pass,
        right_pass=right_pass,
        detected_only_both_lane_pass=detected_only,
        usable_state_pass=usable_state,
        right_lane_pass=right_lane_pass,
        distractor_rejection_pass=distractor_rejection,
        distractor_failure=distractor_failure,
        wrong_high_confidence=wrong_high_confidence,
        fallback_used=result.fallback_used,
        processing_ms=result.processing_ms,
        lane_center_x=state.center.value if state else None,
        state_confidence=state.confidence if state else None,
        lane_center_error=_lane_center_error(state, golden) if state else None,
        heading_error=_heading_error(state, golden, profile) if state else None,
        measurement_confidence=min(result.left_lane.confidence, result.right_lane.confidence),
    )


def aggregate_kpis(
    run_id: int,
    sample_id: str,
    detector_name: str,
    frames: Iterable[FrameKpi],
) -> EvaluationSummary:
    items = list(frames)
    total = len(items)
    if total == 0:
        raise ValueError("at least one frame KPI is required")
    distractor_items = [item for item in items if item.distractor_rejection_pass is not None]
    centers = [item.lane_center_x for item in items if item.lane_center_x is not None]
    center_errors = [
        item.lane_center_error for item in items if item.lane_center_error is not None
    ]
    heading_errors = [item.heading_error for item in items if item.heading_error is not None]
    processing = [item.processing_ms for item in items]
    metrics = {
        "golden_both_lane_detected_pass_rate": _rate(
            item.detected_only_both_lane_pass for item in items
        ),
        "right_lane_pass_rate": _rate(item.right_lane_pass for item in items),
        "distractor_rejection_rate": _rate(
            item.distractor_rejection_pass is True for item in distractor_items
        )
        if distractor_items
        else 0.0,
        "distractor_failure_count": float(sum(item.distractor_failure for item in items)),
        "wrong_high_confidence_count": float(sum(item.wrong_high_confidence for item in items)),
        "usable_low_measurement_count": float(
            sum(
                item.measurement_confidence is not None
                and item.measurement_confidence < 0.40
                and item.state_confidence is not None
                and item.state_confidence >= 0.70
                and item.usable_state_pass
                for item in items
            )
        ),
        "usable_lane_state_pass_rate": _rate(item.usable_state_pass for item in items),
        "fallback_rate": _rate(item.fallback_used for item in items),
        "state_dropout_count": float(
            sum(
                item.state_confidence is not None and item.state_confidence < 0.40
                for item in items
            )
        ),
        "lane_center_error_mean": _mean(center_errors),
        "heading_error_mean": _mean(heading_errors),
        "lane_center_jitter": _mean_abs_step(centers),
        "p95_processing_ms": _nearest_rank_percentile(processing, 0.95),
    }
    return EvaluationSummary(
        run_id=run_id,
        sample_id=sample_id,
        detector_name=detector_name,
        metrics=metrics,
    )


def _classify_lane(lane: Any, golden: LaneAnchors, profile: SampleProfile) -> GoldenPass:
    if lane.anchors is None:
        return "fail"
    return classify_lane_fit(
        lane.anchors,
        golden,
        profile.resolution.width,
        profile.golden_evaluation,
    )


def _wrong_high_confidence(lane: Any, geometry_ok: bool) -> bool:
    return lane.source == "detected" and not geometry_ok and lane.confidence >= 0.70


def _lane_center_error(state: LaneControlState, golden: GoldenFrame) -> float:
    golden_center = (golden.left_lane.bottom_x + golden.right_lane.bottom_x) / 2.0
    return abs(state.center.value - golden_center)


def _heading_error(
    state: LaneControlState,
    golden: GoldenFrame,
    profile: SampleProfile,
) -> float:
    height = profile.resolution.height
    anchors = profile.golden_evaluation.y_anchors_normalized
    bottom_y = anchors["bottom"] * height
    top_y = anchors["top"] * height
    center_bottom = (golden.left_lane.bottom_x + golden.right_lane.bottom_x) / 2.0
    center_top = (golden.left_lane.top_x + golden.right_lane.top_x) / 2.0
    golden_heading = (center_top - center_bottom) / (bottom_y - top_y)
    return abs(state.heading.value - golden_heading)


def _rate(values: Iterable[bool]) -> float:
    items = list(values)
    if not items:
        return 0.0
    return sum(items) / len(items)


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _mean_abs_step(values: list[float]) -> float:
    if len(values) < 2:
        return 0.0
    return sum(abs(curr - prev) for prev, curr in zip(values, values[1:])) / (len(values) - 1)


def _nearest_rank_percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = max(math.ceil(percentile * len(ordered)), 1)
    return ordered[rank - 1]
