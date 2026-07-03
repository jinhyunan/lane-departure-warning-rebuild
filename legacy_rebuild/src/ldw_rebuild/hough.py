import math
from dataclasses import dataclass

import cv2
import numpy as np

from ldw_rebuild.config import LdwConfig
from ldw_rebuild.types import Rect


@dataclass(frozen=True)
class ImageLine:
    x1: float
    y1: float
    x2: float
    y2: float
    estimated: bool = False

    @property
    def slope(self) -> float:
        dx = self.x2 - self.x1
        if abs(dx) < 1e-9:
            return float("inf")
        return (self.y2 - self.y1) / dx


def hough_lines(edges: np.ndarray, cfg: LdwConfig) -> np.ndarray | None:
    return cv2.HoughLines(edges, 1, np.pi / 180, cfg.hough_threshold)


def hough_to_image_line(rho: float, theta: float, roi: Rect) -> ImageLine:
    a = math.cos(theta)
    b = math.sin(theta)
    x0 = a * rho
    y0 = b * rho
    return ImageLine(
        x1=round(x0 + 1000 * (-b)) + roi.x,
        y1=round(y0 + 1000 * a) + roi.y,
        x2=round(x0 - 1000 * (-b)) + roi.x,
        y2=round(y0 - 1000 * a) + roi.y,
    )


def convert_hough_lines(lines: np.ndarray | None, roi: Rect, limit: int = 100) -> list[ImageLine]:
    if lines is None:
        return []
    converted: list[ImageLine] = []
    for line in lines[:limit]:
        rho, theta = line[0]
        converted.append(hough_to_image_line(float(rho), float(theta), roi))
    return converted

