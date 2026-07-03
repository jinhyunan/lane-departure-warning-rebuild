from __future__ import annotations

import math
from dataclasses import dataclass

from ldw_modern.profile_schema import LaneAnchors, SampleProfile


@dataclass(frozen=True)
class Point:
    x: int
    y: int


@dataclass(frozen=True)
class LineSegment:
    x1: float
    y1: float
    x2: float
    y2: float
    source_id: int = 0

    @property
    def slope(self) -> float:
        dx = self.x2 - self.x1
        if abs(dx) < 1e-9:
            return math.inf
        return (self.y2 - self.y1) / dx

    @property
    def length(self) -> float:
        return math.hypot(self.x2 - self.x1, self.y2 - self.y1)

    @property
    def midpoint_x(self) -> float:
        return (self.x1 + self.x2) / 2.0


@dataclass(frozen=True)
class FittedLine:
    slope: float
    intercept: float


def fit_line_from_segments(segments: tuple[LineSegment, ...]) -> FittedLine:
    points: list[tuple[float, float]] = []
    for segment in segments:
        points.append((segment.x1, segment.y1))
        points.append((segment.x2, segment.y2))
    return fit_line_from_points(tuple(points))


def fit_line_from_points(points: tuple[tuple[float, float], ...]) -> FittedLine:
    if len(points) < 2:
        raise ValueError("at least two points are required to fit a line")
    x_mean = sum(point[0] for point in points) / len(points)
    y_mean = sum(point[1] for point in points) / len(points)
    numerator = sum((x - x_mean) * (y - y_mean) for x, y in points)
    denominator = sum((x - x_mean) ** 2 for x, _ in points)
    if abs(denominator) < 1e-9:
        raise ValueError("vertical line cannot be represented as y = mx + b")
    slope = numerator / denominator
    intercept = y_mean - slope * x_mean
    return FittedLine(slope=slope, intercept=intercept)


def x_at_y(line: FittedLine, y_value: float) -> float:
    if abs(line.slope) < 1e-9:
        raise ValueError("near-horizontal line cannot produce stable x_at_y")
    return (y_value - line.intercept) / line.slope


def anchors_for_line(line: FittedLine, profile: SampleProfile) -> LaneAnchors:
    height = profile.resolution.height
    anchors = profile.golden_evaluation.y_anchors_normalized
    return LaneAnchors(
        bottom_x=x_at_y(line, anchors["bottom"] * height),
        mid_x=x_at_y(line, anchors["mid"] * height),
        top_x=x_at_y(line, anchors["top"] * height),
    )


def frame_diagonal(profile: SampleProfile) -> float:
    return math.hypot(profile.resolution.width, profile.resolution.height)
