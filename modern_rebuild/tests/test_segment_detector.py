from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from ldw_modern.profile_schema import ExpectedGeometry, LaneAnchors, load_profile
from ldw_modern.geometry import anchors_for_line, fit_line_from_segments
from ldw_modern.segment_detector import SegmentFirstDetector


MODERN_ROOT = Path(__file__).resolve().parents[1]
TRUE_LEFT = LaneAnchors(bottom_x=220, mid_x=307, top_x=393)
TRUE_RIGHT = LaneAnchors(bottom_x=740, mid_x=653, top_x=567)
ROAD_EDGE = LaneAnchors(bottom_x=890, mid_x=730, top_x=570)


def synthetic_profile():
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")
    synthetic_golden = replace(
        profile.golden_frames[0],
        frame_index=0,
        left_lane=TRUE_LEFT,
        right_lane=TRUE_RIGHT,
    )
    return replace(
        profile,
        expected_geometry=ExpectedGeometry(
            lane_width_bottom_px_range=(500, 540),
            vanishing_y_px_range=(230, 250),
        ),
        golden_frames=(synthetic_golden,),
    )


def clear_two_lane_frame() -> np.ndarray:
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    cv2.line(frame, (220, 497), (393, 324), (0, 255, 255), 8)
    cv2.line(frame, (740, 497), (567, 324), (255, 255, 255), 8)
    return frame


def road_edge_distractor_frame() -> np.ndarray:
    frame = clear_two_lane_frame()
    cv2.line(frame, (890, 497), (570, 324), (190, 190, 190), 6)
    return frame


def right_lane_only_frame() -> np.ndarray:
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    cv2.line(frame, (740, 497), (567, 324), (255, 255, 255), 8)
    return frame


def right_lane_only_gray_frame() -> np.ndarray:
    frame = np.zeros((540, 960), dtype=np.uint8)
    cv2.line(frame, (740, 497), (567, 324), 255, 8)
    return frame


def assert_anchors_close(actual: LaneAnchors, expected: LaneAnchors, abs_px: float = 10) -> None:
    assert actual.bottom_x == pytest.approx(expected.bottom_x, abs=abs_px)
    assert actual.mid_x == pytest.approx(expected.mid_x, abs=abs_px)
    assert actual.top_x == pytest.approx(expected.top_x, abs=abs_px)


def test_segment_first_detector_detects_synthetic_two_lane_frame() -> None:
    result = SegmentFirstDetector().process_frame(clear_two_lane_frame(), synthetic_profile())

    assert result.left_lane.source == "detected"
    assert result.right_lane.source == "detected"
    assert result.fallback_used is False
    assert_anchors_close(result.left_lane.anchors, TRUE_LEFT)
    assert_anchors_close(result.right_lane.anchors, TRUE_RIGHT)
    assert len(result.raw_segments) >= 2
    assert len(result.left_lane.support_segments) >= 2
    assert len(result.right_lane.support_segments) >= 2


def test_right_road_edge_distractor_loses_to_true_right_lane() -> None:
    result = SegmentFirstDetector().process_frame(road_edge_distractor_frame(), synthetic_profile())
    raw_right_anchors = [
        anchors_for_line(fit_line_from_segments((segment,)), synthetic_profile())
        for segment in result.raw_segments
        if segment.slope > 0
    ]

    assert result.right_lane.source == "detected"
    assert any(anchor.bottom_x > 860 and anchor.top_x < 590 for anchor in raw_right_anchors)
    assert_anchors_close(result.right_lane.anchors, TRUE_RIGHT)
    assert abs(result.right_lane.anchors.bottom_x - ROAD_EDGE.bottom_x) > 35
    assert abs(result.right_lane.anchors.mid_x - ROAD_EDGE.mid_x) > 35


def test_one_lane_frame_uses_estimated_fallback_without_claiming_detected_support() -> None:
    result = SegmentFirstDetector().process_frame(right_lane_only_frame(), synthetic_profile())

    assert result.right_lane.source == "detected"
    assert result.left_lane.source == "estimated"
    assert result.fallback_used is True
    assert_anchors_close(result.right_lane.anchors, TRUE_RIGHT)
    assert_anchors_close(result.left_lane.anchors, TRUE_LEFT, abs_px=14)


def test_grayscale_input_does_not_crash_detector() -> None:
    result = SegmentFirstDetector().process_frame(right_lane_only_gray_frame(), synthetic_profile())

    assert result.right_lane.source == "detected"
    assert result.left_lane.source == "estimated"
