from __future__ import annotations

from pathlib import Path

import numpy as np

from ldw_modern.profile_schema import load_profile
from ldw_modern.roi import apply_roi_mask, roi_polygon


MODERN_ROOT = Path(__file__).resolve().parents[1]


def test_roi_polygon_converts_normalized_profile_points_to_pixels() -> None:
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")

    polygon = roi_polygon(profile)

    assert [(point.x, point.y) for point in polygon] == [
        (77, 513),
        (912, 513),
        (557, 313),
        (403, 313),
    ]


def test_apply_roi_mask_keeps_inside_polygon_and_removes_outside_pixels() -> None:
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")
    frame = np.full((540, 960, 3), 255, dtype=np.uint8)

    masked = apply_roi_mask(frame, profile)

    assert masked[500, 480].tolist() == [255, 255, 255]
    assert masked[120, 480].tolist() == [0, 0, 0]
