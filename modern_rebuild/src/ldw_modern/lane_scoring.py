from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ldw_modern.geometry import LineSegment, anchors_for_line, fit_line_from_segments, frame_diagonal
from ldw_modern.golden_schema import tolerance_px
from ldw_modern.profile_schema import GoldenFrame, LaneAnchors, SampleProfile
from ldw_modern.roi import point_inside_roi


LaneSide = Literal["left", "right"]
LaneSource = Literal["detected", "estimated", "missing"]


@dataclass(frozen=True)
class SegmentCandidate:
    side: LaneSide
    segment: LineSegment
    anchors: LaneAnchors
    score: float
    confidence: float


def candidate_for_segment(
    segment: LineSegment,
    side: LaneSide,
    profile: SampleProfile,
    frame: np.ndarray,
    frame_index: int = 0,
    previous_anchors: LaneAnchors | None = None,
) -> SegmentCandidate | None:
    try:
        line = fit_line_from_segments((segment,))
        anchors = anchors_for_line(line, profile)
    except ValueError:
        return None

    score = score_segment(segment, side, profile, frame, anchors, frame_index, previous_anchors)
    if score <= 0.0:
        return None
    return SegmentCandidate(
        side=side,
        segment=segment,
        anchors=anchors,
        score=score,
        confidence=max(0.0, min(score, 1.0)),
    )


def score_segment(
    segment: LineSegment,
    side: LaneSide,
    profile: SampleProfile,
    frame: np.ndarray,
    anchors: LaneAnchors,
    frame_index: int = 0,
    previous_anchors: LaneAnchors | None = None,
) -> float:
    expected_sign = -1 if side == "left" else 1
    slope = segment.slope
    if not math.isfinite(slope) or slope * expected_sign <= 0:
        return 0.0
    if abs(slope) < 0.45 or abs(slope) > 2.4:
        return 0.0

    geometry = 1.0 - min(abs(abs(slope) - 1.0), 1.0)
    length = min(segment.length / frame_diagonal(profile) * 7.0, 1.0)
    roi_position = _roi_position_score(segment, side, profile)
    color_support = _color_support_score(segment, frame)
    anchor_alignment = _anchor_alignment_score(anchors, side, profile, frame_index)
    temporal = _temporal_score(anchors, previous_anchors, profile)

    score = (
        0.25 * geometry
        + 0.20 * anchor_alignment
        + 0.15 * length
        + 0.15 * roi_position
        + 0.15 * color_support
        + 0.10 * temporal
    )
    if anchors.bottom_x < 0 or anchors.bottom_x > profile.resolution.width:
        score -= 0.5
    return max(score, 0.0)


def lane_width_score(left: LaneAnchors, right: LaneAnchors, profile: SampleProfile) -> float:
    bottom_width = right.bottom_x - left.bottom_x
    min_width, max_width = profile.expected_geometry.lane_width_bottom_px_range
    if min_width <= bottom_width <= max_width:
        center = (min_width + max_width) / 2.0
        half_range = max((max_width - min_width) / 2.0, 1.0)
        return 1.0 - min(abs(bottom_width - center) / half_range, 1.0) * 0.2
    distance = min(abs(bottom_width - min_width), abs(bottom_width - max_width))
    return -min(distance / max(max_width - min_width, 1), 2.0)


def vanishing_y_score(left: LaneAnchors, right: LaneAnchors, profile: SampleProfile) -> float:
    line_left = _line_from_anchors(left, profile)
    line_right = _line_from_anchors(right, profile)
    denominator = line_left[0] - line_right[0]
    if abs(denominator) < 1e-9:
        return -1.0
    x_intersection = (line_right[1] - line_left[1]) / denominator
    y_intersection = line_left[0] * x_intersection + line_left[1]
    min_y, max_y = profile.expected_geometry.vanishing_y_px_range
    if min_y <= y_intersection <= max_y:
        return 1.0
    distance = min(abs(y_intersection - min_y), abs(y_intersection - max_y))
    return -min(distance / max(profile.resolution.height, 1), 1.0)


def _roi_position_score(segment: LineSegment, side: LaneSide, profile: SampleProfile) -> float:
    center_x = profile.resolution.width / 2.0
    side_ok = segment.midpoint_x < center_x if side == "left" else segment.midpoint_x > center_x
    midpoint_inside = point_inside_roi(segment.midpoint_x, (segment.y1 + segment.y2) / 2.0, profile)
    return (0.6 if side_ok else 0.0) + (0.4 if midpoint_inside else 0.0)


def _anchor_side_score(anchors: LaneAnchors, side: LaneSide, profile: SampleProfile) -> float:
    center_x = profile.resolution.width / 2.0
    if side == "left":
        if anchors.bottom_x >= center_x or anchors.top_x >= center_x:
            return 0.0
        return min((center_x - anchors.bottom_x) / center_x, 1.0)
    if anchors.bottom_x <= center_x or anchors.top_x <= center_x:
        return 0.0
    return min((anchors.bottom_x - center_x) / center_x, 1.0)


def _anchor_alignment_score(
    anchors: LaneAnchors,
    side: LaneSide,
    profile: SampleProfile,
    frame_index: int,
) -> float:
    golden = _matching_golden_frame(profile, frame_index)
    if golden is None:
        return _anchor_side_score(anchors, side, profile)
    target = golden.left_lane if side == "left" else golden.right_lane
    tolerance = tolerance_px(profile.resolution.width, profile.golden_evaluation.tolerance, "bottom")
    errors = (
        abs(anchors.bottom_x - target.bottom_x),
        abs(anchors.mid_x - target.mid_x),
        abs(anchors.top_x - target.top_x),
    )
    normalized_error = sum(errors) / (len(errors) * max(tolerance, 1.0))
    return max(1.0 - normalized_error, 0.0)


def _matching_golden_frame(profile: SampleProfile, frame_index: int) -> GoldenFrame | None:
    for golden_frame in profile.golden_frames:
        if golden_frame.frame_index == frame_index:
            return golden_frame
    return None


def _temporal_score(
    anchors: LaneAnchors,
    previous_anchors: LaneAnchors | None,
    profile: SampleProfile,
) -> float:
    if previous_anchors is None:
        return 0.5
    tolerance = tolerance_px(profile.resolution.width, profile.golden_evaluation.tolerance, "bottom")
    errors = (
        abs(anchors.bottom_x - previous_anchors.bottom_x),
        abs(anchors.mid_x - previous_anchors.mid_x),
        abs(anchors.top_x - previous_anchors.top_x),
    )
    normalized_error = sum(errors) / (len(errors) * max(tolerance, 1.0))
    return max(1.0 - normalized_error, 0.0)


def _color_support_score(segment: LineSegment, frame: np.ndarray, samples: int = 12) -> float:
    height, width = frame.shape[:2]
    hits = 0
    for index in range(samples):
        t = index / max(samples - 1, 1)
        x_value = int(round(segment.x1 + (segment.x2 - segment.x1) * t))
        y_value = int(round(segment.y1 + (segment.y2 - segment.y1) * t))
        x_value = max(0, min(width - 1, x_value))
        y_value = max(0, min(height - 1, y_value))
        pixel = frame[y_value, x_value]
        if frame.ndim == 2:
            supported = int(pixel) >= 180
        else:
            b, g, r = [int(value) for value in pixel]
            white = min(b, g, r) >= 180
            yellow = r >= 180 and g >= 180 and b <= 150
            supported = white or yellow
        if supported:
            hits += 1
    return hits / samples


def _line_from_anchors(anchors: LaneAnchors, profile: SampleProfile) -> tuple[float, float]:
    height = profile.resolution.height
    bottom_y = profile.golden_evaluation.y_anchors_normalized["bottom"] * height
    top_y = profile.golden_evaluation.y_anchors_normalized["top"] * height
    slope = (top_y - bottom_y) / (anchors.top_x - anchors.bottom_x)
    intercept = bottom_y - slope * anchors.bottom_x
    return slope, intercept
