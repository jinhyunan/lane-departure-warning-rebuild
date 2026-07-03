from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ldw_modern.control_state import (
    measurement_from_detection,
    update_lane_state,
    update_warning_state,
)
from ldw_modern.evaluation_metrics import evaluate_frame
from ldw_modern.improved_detector import ImprovedSegmentDetector
from ldw_modern.ml_adapter import LanePointPrediction, LanePrediction
from ldw_modern.profile_schema import ExpectedGeometry, LaneAnchors, load_profile
from ldw_modern.segment_detector import DetectionResult


MODERN_ROOT = Path(__file__).resolve().parents[1]
TRUE_LEFT = LaneAnchors(bottom_x=220, mid_x=307, top_x=393)
TRUE_RIGHT = LaneAnchors(bottom_x=740, mid_x=653, top_x=567)


def synthetic_profile():
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")
    synthetic_golden = replace(
        profile.golden_frames[0],
        frame_index=0,
        scene_tags=("clear_lane_visible",),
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


def points_at_golden_y(profile, anchors: LaneAnchors) -> tuple[tuple[float, float], ...]:
    y_anchors = profile.golden_evaluation.y_anchors_normalized
    height = profile.resolution.height
    return (
        (anchors.bottom_x, y_anchors["bottom"] * height),
        (anchors.mid_x, y_anchors["mid"] * height),
        (anchors.top_x, y_anchors["top"] * height),
    )


class FakeMlModel:
    def predict(self, frame: np.ndarray, profile) -> LanePrediction:
        del frame
        shifted_left = TRUE_LEFT.with_updates(bottom_x=225, mid_x=312, top_x=398)
        shifted_right = TRUE_RIGHT.with_updates(bottom_x=735, mid_x=648, top_x=562)
        return LanePrediction(
            left=LanePointPrediction(points_at_golden_y(profile, shifted_left), confidence=0.77),
            right=LanePointPrediction(points_at_golden_y(profile, shifted_right), confidence=0.76),
        )


def test_improved_segment_detector_returns_detection_result() -> None:
    result = ImprovedSegmentDetector().process_frame(
        clear_two_lane_frame(),
        synthetic_profile(),
        frame_index=0,
    )

    assert isinstance(result, DetectionResult)


def test_improved_segment_detector_uses_injected_ml_model() -> None:
    profile = synthetic_profile()
    result = ImprovedSegmentDetector(ml_model=FakeMlModel()).process_frame(
        clear_two_lane_frame(),
        profile,
        frame_index=5,
    )

    assert result.frame_index == 5
    assert result.left_lane.source == "detected"
    assert result.right_lane.source == "detected"
    assert result.left_lane.anchors.bottom_x == 225
    assert result.right_lane.anchors.bottom_x == 735
    assert result.left_lane.confidence == 0.77
    assert result.right_lane.confidence == 0.76


def test_improved_segment_detector_result_feeds_control_and_evaluation() -> None:
    profile = synthetic_profile()
    result = ImprovedSegmentDetector().process_frame(
        clear_two_lane_frame(),
        profile,
        frame_index=0,
    )

    measurement = measurement_from_detection(result, profile)
    state = update_lane_state(None, measurement, dt=1 / 30)
    decision = update_warning_state(state, None, profile)
    kpi = evaluate_frame(result, profile.golden_frames[0], profile, state=state)

    assert measurement is not None
    assert decision.frame_index == state.frame_index
    assert kpi.frame_index == result.frame_index
    assert kpi.usable_state_pass is True
