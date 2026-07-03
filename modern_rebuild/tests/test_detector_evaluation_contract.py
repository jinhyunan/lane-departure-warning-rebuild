from __future__ import annotations

from ldw_modern.profile_schema import LaneAnchors
from ldw_modern.segment_detector import DetectionMetrics, LaneFit


def test_estimated_fallback_does_not_count_as_detected_only_success() -> None:
    left = LaneFit(
        side="left",
        source="estimated",
        anchors=LaneAnchors(bottom_x=220, mid_x=307, top_x=393),
        confidence=0.45,
    )
    right = LaneFit(
        side="right",
        source="detected",
        anchors=LaneAnchors(bottom_x=740, mid_x=653, top_x=567),
        confidence=0.80,
    )

    metrics = DetectionMetrics.from_lanes(left, right)

    assert metrics.detected_only_both_lane_pass is False
    assert metrics.usable_state_pass is True
    assert metrics.fallback_rate_frame == 1
