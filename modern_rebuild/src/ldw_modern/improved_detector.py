from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from ldw_modern.ml_adapter import LanePrediction, prediction_to_detection
from ldw_modern.profile_schema import LaneAnchors, SampleProfile
from ldw_modern.segment_detector import DetectionMetrics, DetectionResult, LaneFit, SegmentFirstDetector


class MlLanePredictor(Protocol):
    def predict(self, frame: np.ndarray, profile: SampleProfile) -> LanePrediction: ...


@dataclass(frozen=True)
class ImprovedDetectionResult(DetectionResult):
    detector_name: str = "segment_control"
    ml_used: bool = False
    ml_accepted: bool = False
    ml_confidence: float = 0.0


@dataclass(frozen=True)
class ImprovedSegmentDetector:
    base: SegmentFirstDetector = field(default_factory=SegmentFirstDetector)
    ml_model: MlLanePredictor | None = None
    ml_agreement_tolerance_px: float = 45.0

    @property
    def detector_name(self) -> str:
        if self.ml_model is None:
            return "segment_control"
        return getattr(self.ml_model, "detector_name", "ml_regressor_hybrid")

    def process_frame(
        self,
        frame: np.ndarray,
        profile: SampleProfile,
        frame_index: int = 0,
        previous: DetectionResult | None = None,
    ) -> DetectionResult:
        base_result = self.base.process_frame(
            frame,
            profile,
            frame_index=frame_index,
            previous=previous,
        )
        if self.ml_model is not None:
            prediction = self.ml_model.predict(frame, profile)
            ml_result = prediction_to_detection(
                prediction,
                profile,
                frame_index=frame_index,
            )
            accepted = _ml_result_is_accepted(
                ml_result,
                base_result,
                tolerance_px=self.ml_agreement_tolerance_px,
            )
            chosen = ml_result if accepted else base_result
            return _with_metadata(
                chosen,
                detector_name=self.detector_name,
                ml_used=True,
                ml_accepted=accepted,
                ml_confidence=_min_lane_confidence(ml_result),
            )
        return _with_metadata(
            base_result,
            detector_name=self.detector_name,
            ml_used=False,
            ml_accepted=False,
            ml_confidence=0.0,
        )


def _with_metadata(
    result: DetectionResult,
    *,
    detector_name: str,
    ml_used: bool,
    ml_accepted: bool,
    ml_confidence: float,
) -> ImprovedDetectionResult:
    return ImprovedDetectionResult(
        frame_index=result.frame_index,
        raw_segments=result.raw_segments,
        left_lane=result.left_lane,
        right_lane=result.right_lane,
        fallback_used=result.fallback_used,
        processing_ms=result.processing_ms,
        metrics=DetectionMetrics.from_lanes(result.left_lane, result.right_lane),
        detector_name=detector_name,
        ml_used=ml_used,
        ml_accepted=ml_accepted,
        ml_confidence=ml_confidence,
    )


def _ml_result_is_accepted(
    ml_result: DetectionResult,
    base_result: DetectionResult,
    *,
    tolerance_px: float,
) -> bool:
    if not _usable(ml_result.left_lane) or not _usable(ml_result.right_lane):
        return False
    if not _usable(base_result.left_lane) or not _usable(base_result.right_lane):
        return True
    assert ml_result.left_lane.anchors is not None
    assert ml_result.right_lane.anchors is not None
    assert base_result.left_lane.anchors is not None
    assert base_result.right_lane.anchors is not None
    return (
        _anchor_distance(ml_result.left_lane.anchors, base_result.left_lane.anchors)
        <= tolerance_px
        and _anchor_distance(ml_result.right_lane.anchors, base_result.right_lane.anchors)
        <= tolerance_px
    )


def _usable(lane: LaneFit) -> bool:
    return lane.source in {"detected", "estimated"} and lane.anchors is not None


def _anchor_distance(first: LaneAnchors, second: LaneAnchors) -> float:
    return max(
        abs(first.bottom_x - second.bottom_x),
        abs(first.mid_x - second.mid_x),
        abs(first.top_x - second.top_x),
    )


def _min_lane_confidence(result: DetectionResult) -> float:
    confidences = [
        lane.confidence
        for lane in (result.left_lane, result.right_lane)
        if lane.source == "detected"
    ]
    return min(confidences) if confidences else 0.0
