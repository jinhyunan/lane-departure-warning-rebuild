from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np

from ldw_modern.geometry import FittedLine, LineSegment, anchors_for_line, fit_line_from_segments
from ldw_modern.lane_scoring import (
    LaneSide,
    LaneSource,
    SegmentCandidate,
    candidate_for_segment,
    lane_width_score,
    vanishing_y_score,
)
from ldw_modern.profile_schema import LaneAnchors, SampleProfile
from ldw_modern.segments import HoughPConfig, PreprocessConfig, detect_segments, preprocess_edges


@dataclass(frozen=True)
class LaneFit:
    side: LaneSide
    source: LaneSource
    anchors: LaneAnchors | None = None
    line: FittedLine | None = None
    confidence: float = 0.0
    support_segments: tuple[LineSegment, ...] = ()
    score: float = 0.0


@dataclass(frozen=True)
class DetectionMetrics:
    detected_only_both_lane_pass: bool
    usable_state_pass: bool
    fallback_rate_frame: int

    @classmethod
    def from_lanes(cls, left: LaneFit, right: LaneFit) -> "DetectionMetrics":
        detected_both = left.source == "detected" and right.source == "detected"
        usable = left.source in {"detected", "estimated"} and right.source in {
            "detected",
            "estimated",
        }
        fallback = int(left.source == "estimated" or right.source == "estimated")
        return cls(
            detected_only_both_lane_pass=detected_both,
            usable_state_pass=usable,
            fallback_rate_frame=fallback,
        )


@dataclass(frozen=True)
class DetectionResult:
    frame_index: int
    raw_segments: tuple[LineSegment, ...]
    left_lane: LaneFit
    right_lane: LaneFit
    fallback_used: bool
    processing_ms: float
    metrics: DetectionMetrics


@dataclass(frozen=True)
class SegmentFirstDetector:
    preprocess_config: PreprocessConfig = PreprocessConfig()
    hough_config: HoughPConfig = HoughPConfig(threshold=18, min_line_length=35, max_line_gap=20)

    def process_frame(
        self,
        frame: np.ndarray,
        profile: SampleProfile,
        frame_index: int = 0,
        previous: DetectionResult | None = None,
    ) -> DetectionResult:
        start = time.perf_counter()
        edges = preprocess_edges(frame, profile, self.preprocess_config)
        raw_segments = detect_segments(edges, self.hough_config)
        candidates = _candidate_segments(raw_segments, profile, frame, frame_index, previous)
        left, right = _select_lane_pair(candidates, profile)
        left, right = _apply_fallback(left, right, profile)
        processing_ms = (time.perf_counter() - start) * 1000.0
        metrics = DetectionMetrics.from_lanes(left, right)
        return DetectionResult(
            frame_index=frame_index,
            raw_segments=raw_segments,
            left_lane=left,
            right_lane=right,
            fallback_used=metrics.fallback_rate_frame == 1,
            processing_ms=processing_ms,
            metrics=metrics,
        )


def _candidate_segments(
    segments: tuple[LineSegment, ...],
    profile: SampleProfile,
    frame: np.ndarray,
    frame_index: int,
    previous: DetectionResult | None,
) -> list[SegmentCandidate]:
    candidates: list[SegmentCandidate] = []
    previous_left = _previous_anchors(previous.left_lane if previous else None)
    previous_right = _previous_anchors(previous.right_lane if previous else None)
    for segment in segments:
        if segment.slope < 0:
            candidate = candidate_for_segment(
                segment,
                "left",
                profile,
                frame,
                frame_index=frame_index,
                previous_anchors=previous_left,
            )
        elif segment.slope > 0:
            candidate = candidate_for_segment(
                segment,
                "right",
                profile,
                frame,
                frame_index=frame_index,
                previous_anchors=previous_right,
            )
        else:
            candidate = None
        if candidate is not None:
            candidates.append(candidate)
    return candidates


def _select_lane_pair(
    candidates: list[SegmentCandidate],
    profile: SampleProfile,
) -> tuple[LaneFit, LaneFit]:
    left_candidates = [candidate for candidate in candidates if candidate.side == "left"]
    right_candidates = [candidate for candidate in candidates if candidate.side == "right"]

    if not left_candidates and not right_candidates:
        return _missing("left"), _missing("right")

    best_pair: tuple[SegmentCandidate, SegmentCandidate] | None = None
    best_score = float("-inf")
    for left in left_candidates:
        for right in right_candidates:
            pair_score = (
                left.score
                + right.score
                + lane_width_score(left.anchors, right.anchors, profile)
                + vanishing_y_score(left.anchors, right.anchors, profile)
            )
            if pair_score > best_score:
                best_pair = (left, right)
                best_score = pair_score

    if best_pair is not None and best_score > 0.0:
        return _lane_from_candidates(
            "left",
            _support_group(best_pair[0], left_candidates),
            profile,
        ), _lane_from_candidates(
            "right",
            _support_group(best_pair[1], right_candidates),
            profile,
        )

    if left_candidates:
        return _lane_from_candidates(
            "left",
            _support_group(max(left_candidates, key=lambda item: item.score), left_candidates),
            profile,
        ), _missing("right")
    return _missing("left"), _lane_from_candidates(
        "right",
        _support_group(max(right_candidates, key=lambda item: item.score), right_candidates),
        profile,
    )


def _previous_anchors(lane: LaneFit | None) -> LaneAnchors | None:
    if lane is None or lane.source != "detected":
        return None
    return lane.anchors


def _support_group(
    selected: SegmentCandidate,
    candidates: list[SegmentCandidate],
    tolerance_px: float = 28.0,
) -> tuple[SegmentCandidate, ...]:
    support = [
        candidate
        for candidate in candidates
        if _anchor_distance(candidate.anchors, selected.anchors) <= tolerance_px
    ]
    if selected not in support:
        support.append(selected)
    return tuple(sorted(support, key=lambda candidate: candidate.score, reverse=True))


def _anchor_distance(first: LaneAnchors, second: LaneAnchors) -> float:
    return max(
        abs(first.bottom_x - second.bottom_x),
        abs(first.mid_x - second.mid_x),
        abs(first.top_x - second.top_x),
    )


def _lane_from_candidates(
    side: LaneSide,
    candidates: tuple[SegmentCandidate, ...],
    profile: SampleProfile,
) -> LaneFit:
    segments = tuple(candidate.segment for candidate in candidates)
    line = fit_line_from_segments(segments)
    anchors = anchors_for_line(line, profile)
    score = sum(candidate.score for candidate in candidates) / len(candidates)
    confidence = sum(candidate.confidence for candidate in candidates) / len(candidates)
    return LaneFit(
        side=side,
        source="detected",
        anchors=anchors,
        line=line,
        confidence=confidence,
        support_segments=segments,
        score=score,
    )


def _missing(side: LaneSide) -> LaneFit:
    return LaneFit(side=side, source="missing")


def _apply_fallback(left: LaneFit, right: LaneFit, profile: SampleProfile) -> tuple[LaneFit, LaneFit]:
    if left.source == "missing" and right.source == "detected" and right.anchors is not None:
        return _estimate_missing_left(right, profile), right
    if right.source == "missing" and left.source == "detected" and left.anchors is not None:
        return left, _estimate_missing_right(left, profile)
    return left, right


def _estimate_missing_left(right: LaneFit, profile: SampleProfile) -> LaneFit:
    assert right.anchors is not None
    width = _expected_bottom_lane_width(profile)
    vanishing_y = _expected_vanishing_y(profile)
    line = _estimate_line_from_opposite(right.anchors, "left", width, vanishing_y, profile)
    return LaneFit(
        side="left",
        source="estimated",
        anchors=anchors_for_line(line, profile),
        line=line,
        confidence=max(right.confidence - 0.25, 0.0),
    )


def _estimate_missing_right(left: LaneFit, profile: SampleProfile) -> LaneFit:
    assert left.anchors is not None
    width = _expected_bottom_lane_width(profile)
    vanishing_y = _expected_vanishing_y(profile)
    line = _estimate_line_from_opposite(left.anchors, "right", width, vanishing_y, profile)
    return LaneFit(
        side="right",
        source="estimated",
        anchors=anchors_for_line(line, profile),
        line=line,
        confidence=max(left.confidence - 0.25, 0.0),
    )


def _estimate_line_from_opposite(
    opposite: LaneAnchors,
    missing_side: LaneSide,
    bottom_width: float,
    vanishing_y: float,
    profile: SampleProfile,
) -> FittedLine:
    height = profile.resolution.height
    bottom_y = profile.golden_evaluation.y_anchors_normalized["bottom"] * height
    vanishing_x = _interpolate_opposite_x_at_y(opposite, vanishing_y, profile)
    if missing_side == "left":
        bottom_x = opposite.bottom_x - bottom_width
    else:
        bottom_x = opposite.bottom_x + bottom_width
    slope = (vanishing_y - bottom_y) / (vanishing_x - bottom_x)
    intercept = bottom_y - slope * bottom_x
    return FittedLine(slope=slope, intercept=intercept)


def _interpolate_opposite_x_at_y(
    anchors: LaneAnchors,
    y_value: float,
    profile: SampleProfile,
) -> float:
    height = profile.resolution.height
    bottom_y = profile.golden_evaluation.y_anchors_normalized["bottom"] * height
    top_y = profile.golden_evaluation.y_anchors_normalized["top"] * height
    slope = (top_y - bottom_y) / (anchors.top_x - anchors.bottom_x)
    intercept = bottom_y - slope * anchors.bottom_x
    return (y_value - intercept) / slope


def _expected_bottom_lane_width(profile: SampleProfile) -> float:
    min_width, max_width = profile.expected_geometry.lane_width_bottom_px_range
    return (min_width + max_width) / 2.0


def _expected_vanishing_y(profile: SampleProfile) -> float:
    min_y, max_y = profile.expected_geometry.vanishing_y_px_range
    return (min_y + max_y) / 2.0
