from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np

from ldw_modern.geometry import LineSegment
from ldw_modern.improved_detector import ImprovedDetectionResult
from ldw_modern.profile_schema import ExpectedGeometry, LaneAnchors, load_profile
from ldw_modern.segment_detector import DetectionMetrics, DetectionResult, LaneFit
from ldw_modern.visualization import annotate_modern_frame


MODERN_ROOT = Path(__file__).resolve().parents[1]
TRUE_LEFT = LaneAnchors(bottom_x=220, mid_x=307, top_x=393)
TRUE_RIGHT = LaneAnchors(bottom_x=740, mid_x=653, top_x=567)


def synthetic_profile():
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")
    return replace(
        profile,
        expected_geometry=ExpectedGeometry(
            lane_width_bottom_px_range=(500, 540),
            vanishing_y_px_range=(230, 250),
        ),
    )


def blank_frame() -> np.ndarray:
    return np.zeros((540, 960, 3), dtype=np.uint8)


def lane(
    side: str,
    source: str,
    anchors: LaneAnchors | None,
    *,
    confidence: float = 0.8,
    support_segments: tuple[LineSegment, ...] = (),
) -> LaneFit:
    return LaneFit(
        side=side,
        source=source,
        anchors=anchors,
        confidence=confidence,
        support_segments=support_segments,
    )


def result(left: LaneFit, right: LaneFit, frame_index: int = 0) -> DetectionResult:
    return DetectionResult(
        frame_index=frame_index,
        raw_segments=(),
        left_lane=left,
        right_lane=right,
        fallback_used=left.source == "estimated" or right.source == "estimated",
        processing_ms=12.0,
        metrics=DetectionMetrics.from_lanes(left, right),
    )


def test_annotate_modern_frame_preserves_shape_and_draws_detected_lanes() -> None:
    frame = blank_frame()
    detection = result(
        lane(
            "left",
            "detected",
            TRUE_LEFT,
            support_segments=(
                LineSegment(222, 497, 306, 411, source_id=1),
                LineSegment(310, 408, 390, 326, source_id=2),
            ),
        ),
        lane(
            "right",
            "detected",
            TRUE_RIGHT,
            support_segments=(
                LineSegment(738, 497, 654, 411, source_id=3),
                LineSegment(650, 408, 570, 326, source_id=4),
            ),
        ),
    )

    annotated = annotate_modern_frame(frame, detection, synthetic_profile(), title="first modern")

    assert annotated.shape == frame.shape
    assert int(np.count_nonzero(annotated - frame)) > 0
    assert tuple(annotated[497, 220]) != (0, 0, 0)
    assert tuple(annotated[497, 740]) != (0, 0, 0)
    assert tuple(annotated[411, 306]) != (0, 0, 0)
    assert tuple(annotated[22, 18]) != (0, 0, 0)


def test_annotate_modern_frame_handles_estimated_and_missing_lanes() -> None:
    frame = blank_frame()
    fallback = result(
        lane("left", "estimated", TRUE_LEFT, confidence=0.45),
        LaneFit(side="right", source="missing"),
    )

    annotated = annotate_modern_frame(frame, fallback, synthetic_profile(), title="fallback")

    assert annotated.shape == frame.shape
    assert int(np.count_nonzero(annotated - frame)) > 0
    assert tuple(annotated[497, 220]) != (0, 0, 0)


def test_annotate_modern_frame_draws_ml_status_metadata() -> None:
    frame = blank_frame()
    base = result(lane("left", "detected", TRUE_LEFT), lane("right", "detected", TRUE_RIGHT))
    detection = ImprovedDetectionResult(
        frame_index=base.frame_index,
        raw_segments=base.raw_segments,
        left_lane=base.left_lane,
        right_lane=base.right_lane,
        fallback_used=base.fallback_used,
        processing_ms=base.processing_ms,
        metrics=base.metrics,
        detector_name="ml_regressor_hybrid",
        ml_used=True,
        ml_accepted=False,
        ml_confidence=0.42,
    )

    annotated = annotate_modern_frame(frame, detection, synthetic_profile(), title="improved")

    assert annotated.shape == frame.shape
    assert int(np.count_nonzero(annotated[82:98, 16:170])) > 0
