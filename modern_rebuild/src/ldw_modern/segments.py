from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from ldw_modern.geometry import LineSegment
from ldw_modern.profile_schema import SampleProfile
from ldw_modern.roi import apply_roi_mask


@dataclass(frozen=True)
class PreprocessConfig:
    blur_kernel: int = 5
    canny_low: int = 50
    canny_high: int = 150


@dataclass(frozen=True)
class HoughPConfig:
    rho: float = 1.0
    theta_deg: float = 1.0
    threshold: int = 20
    min_line_length: int = 20
    max_line_gap: int = 20


def preprocess_edges(
    frame: np.ndarray,
    profile: SampleProfile,
    config: PreprocessConfig | None = None,
) -> np.ndarray:
    cfg = config or PreprocessConfig()
    masked = apply_roi_mask(frame, profile)
    gray = masked if masked.ndim == 2 else cv2.cvtColor(masked, cv2.COLOR_BGR2GRAY)
    if cfg.blur_kernel > 1:
        gray = cv2.GaussianBlur(gray, (cfg.blur_kernel, cfg.blur_kernel), 0)
    return cv2.Canny(gray, cfg.canny_low, cfg.canny_high, apertureSize=3)


def detect_segments(
    edges: np.ndarray,
    config: HoughPConfig | None = None,
) -> tuple[LineSegment, ...]:
    cfg = config or HoughPConfig()
    raw_lines = cv2.HoughLinesP(
        edges,
        rho=cfg.rho,
        theta=math.radians(cfg.theta_deg),
        threshold=cfg.threshold,
        minLineLength=cfg.min_line_length,
        maxLineGap=cfg.max_line_gap,
    )
    if raw_lines is None:
        return ()

    lines = raw_lines.reshape(-1, 4)
    segments: list[LineSegment] = []
    for source_id, line in enumerate(lines):
        x1, y1, x2, y2 = [float(value) for value in line]
        segments.append(LineSegment(x1=x1, y1=y1, x2=x2, y2=y2, source_id=source_id))
    return tuple(segments)
