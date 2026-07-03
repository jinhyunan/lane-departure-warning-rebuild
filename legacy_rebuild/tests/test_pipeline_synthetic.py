import cv2
import numpy as np

from ldw_rebuild.config import LdwConfig
from ldw_rebuild.pipeline import LdwPipeline


def synthetic_two_lane_frame() -> np.ndarray:
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.line(frame, (220, 475), (310, 220), (255, 255, 255), 8)
    cv2.line(frame, (460, 475), (370, 220), (255, 255, 255), 8)
    return frame


def test_pipeline_detects_synthetic_straight_lanes():
    pipeline = LdwPipeline(LdwConfig())
    result = pipeline.process_frame(synthetic_two_lane_frame())
    assert len(result.lanes) >= 2
    assert not any(line.estimated for line in result.lanes)
    assert result.vanishing_point is not None
    assert result.warning is False
    assert result.edges.shape == (144, 512)


def test_pipeline_does_not_warn_on_repeated_centered_straight_lanes():
    pipeline = LdwPipeline(LdwConfig())
    results = [pipeline.process_frame(synthetic_two_lane_frame()) for _ in range(3)]
    assert [result.warning for result in results] == [False, False, False]


def test_pipeline_estimates_missing_lane_from_one_detected_lane():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    cv2.line(frame, (460, 475), (370, 220), (255, 255, 255), 8)
    pipeline = LdwPipeline(LdwConfig())
    result = pipeline.process_frame(frame)
    assert len(result.lanes) >= 2
    assert any(line.estimated for line in result.lanes)
    assert result.vanishing_point is not None
