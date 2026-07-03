from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from ldw_modern.geometry import LineSegment, anchors_for_line, fit_line_from_segments
from ldw_modern.profile_schema import ExpectedGeometry, load_profile
from ldw_modern.segments import HoughPConfig, detect_segments, preprocess_edges


MODERN_ROOT = Path(__file__).resolve().parents[1]


def synthetic_profile():
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")
    return replace(
        profile,
        expected_geometry=ExpectedGeometry(
            lane_width_bottom_px_range=(500, 540),
            vanishing_y_px_range=(230, 250),
        ),
    )


def clear_two_lane_frame() -> np.ndarray:
    frame = np.zeros((540, 960, 3), dtype=np.uint8)
    cv2.line(frame, (220, 497), (393, 324), (0, 255, 255), 8)
    cv2.line(frame, (740, 497), (567, 324), (255, 255, 255), 8)
    return frame


def test_line_segment_fit_produces_expected_anchor_positions() -> None:
    profile = synthetic_profile()
    segment = LineSegment(220, 497, 393, 324)

    line = fit_line_from_segments((segment,))
    anchors = anchors_for_line(line, profile)

    assert anchors.bottom_x == pytest.approx(220, abs=0.5)
    assert anchors.mid_x == pytest.approx(307, abs=0.5)
    assert anchors.top_x == pytest.approx(393, abs=0.5)


def test_houghp_detects_segments_in_full_frame_coordinates() -> None:
    profile = synthetic_profile()
    frame = clear_two_lane_frame()

    edges = preprocess_edges(frame, profile)
    segments = detect_segments(edges, HoughPConfig(threshold=18, min_line_length=35, max_line_gap=20))

    assert len(segments) >= 2
    assert any(segment.slope < -0.6 for segment in segments)
    assert any(segment.slope > 0.6 for segment in segments)
    assert all(0 <= segment.x1 < 960 and 0 <= segment.x2 < 960 for segment in segments)
    assert all(0 <= segment.y1 < 540 and 0 <= segment.y2 < 540 for segment in segments)
