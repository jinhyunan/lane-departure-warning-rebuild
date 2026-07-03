from ldw_rebuild.config import LdwConfig
from ldw_rebuild.geometry import (
    estimate_missing_lane,
    lane_distance_limit_px,
    line_intersection,
    select_lane_candidates,
    x_at_y,
)
from ldw_rebuild.hough import ImageLine


def test_select_lane_candidates_rejects_flat_and_far_lines():
    cfg = LdwConfig()
    lines = [
        ImageLine(220, 470, 310, 250),
        ImageLine(460, 470, 370, 250),
        ImageLine(0, 100, 640, 100),
        ImageLine(5, 470, 30, 250),
    ]
    left, right = select_lane_candidates(lines, 640, 480, cfg)
    assert left is not None
    assert right is not None
    assert left.slope < 0
    assert right.slope > 0


def test_lane_distance_limit_scales_from_original_reference_width():
    cfg = LdwConfig()
    assert lane_distance_limit_px(640, cfg) == 150.0
    assert lane_distance_limit_px(960, cfg) == 225.0


def test_select_lane_candidates_scales_distance_for_wider_frames():
    cfg = LdwConfig()
    lines = [
        ImageLine(300, 540, 430, 330),
        ImageLine(760, 540, 560, 330),
    ]
    left, right = select_lane_candidates(lines, 960, 540, cfg)
    assert left is not None
    assert right is not None
    assert left.slope < 0
    assert right.slope > 0


def test_line_intersection_returns_vanishing_point():
    left = ImageLine(160, 480, 300, 200)
    right = ImageLine(480, 480, 340, 200)
    point = line_intersection(left, right)
    assert point is not None
    assert 315 <= point.x <= 345
    assert 150 <= point.y <= 170


def test_estimate_missing_lane_offsets_bottom_point():
    cfg = LdwConfig()
    right = ImageLine(480, 475, 340, 270)
    missing_left = estimate_missing_lane(right, 480, 380, "left", cfg)
    assert missing_left.y1 == 270.0
    assert missing_left.y2 == 475.2
    assert missing_left.x2 < x_at_y(right, missing_left.y2)
