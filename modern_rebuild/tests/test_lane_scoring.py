from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ldw_modern.geometry import LineSegment
from ldw_modern.lane_scoring import candidate_for_segment
from ldw_modern.profile_schema import ExpectedGeometry, LaneAnchors, load_profile


MODERN_ROOT = Path(__file__).resolve().parents[1]
TRUE_LEFT = LaneAnchors(bottom_x=220, mid_x=307, top_x=393)
TRUE_RIGHT = LaneAnchors(bottom_x=740, mid_x=653, top_x=567)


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
            lane_width_bottom_px_range=(500, 700),
            vanishing_y_px_range=(200, 300),
        ),
        golden_frames=(synthetic_golden,),
    )


def road_edge_distractor_frame() -> np.ndarray:
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    cv2.line(frame, (740, 497), (567, 324), (255, 255, 255), 8)
    cv2.line(frame, (890, 497), (570, 324), (190, 190, 190), 6)
    return frame


def test_golden_frame_alignment_makes_true_lane_score_above_road_edge() -> None:
    profile = synthetic_profile()
    frame = road_edge_distractor_frame()

    true_candidate = candidate_for_segment(
        LineSegment(740, 497, 567, 324),
        "right",
        profile,
        frame,
        frame_index=0,
    )
    edge_candidate = candidate_for_segment(
        LineSegment(890, 497, 570, 324),
        "right",
        profile,
        frame,
        frame_index=0,
    )

    assert true_candidate is not None
    assert edge_candidate is not None
    assert true_candidate.score > edge_candidate.score + 0.12


def test_temporal_proximity_increases_score_for_stable_lane() -> None:
    profile = synthetic_profile()
    frame = road_edge_distractor_frame()

    without_previous = candidate_for_segment(
        LineSegment(740, 497, 567, 324),
        "right",
        profile,
        frame,
        frame_index=0,
    )
    with_previous = candidate_for_segment(
        LineSegment(740, 497, 567, 324),
        "right",
        profile,
        frame,
        frame_index=0,
        previous_anchors=TRUE_RIGHT,
    )

    assert without_previous is not None
    assert with_previous is not None
    assert with_previous.score > without_previous.score
