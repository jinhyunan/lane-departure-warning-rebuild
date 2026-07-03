from __future__ import annotations

import cv2
import numpy as np

from ldw_modern.geometry import Point
from ldw_modern.profile_schema import SampleProfile


def roi_polygon(profile: SampleProfile) -> tuple[Point, ...]:
    points = profile.roi_policy.points_normalized
    width = profile.resolution.width
    height = profile.resolution.height
    ordered = ("bottom_left", "bottom_right", "top_right", "top_left")
    return tuple(
        Point(x=round(points[name][0] * width), y=round(points[name][1] * height))
        for name in ordered
    )


def apply_roi_mask(frame: np.ndarray, profile: SampleProfile) -> np.ndarray:
    polygon = np.array([[(point.x, point.y) for point in roi_polygon(profile)]], dtype=np.int32)
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, polygon, 255)
    if frame.ndim == 2:
        return cv2.bitwise_and(frame, frame, mask=mask)
    return cv2.bitwise_and(frame, frame, mask=mask)


def point_inside_roi(x_value: float, y_value: float, profile: SampleProfile) -> bool:
    polygon = np.array([(point.x, point.y) for point in roi_polygon(profile)], dtype=np.float32)
    return cv2.pointPolygonTest(polygon, (float(x_value), float(y_value)), False) >= 0
