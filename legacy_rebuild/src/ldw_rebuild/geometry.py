import math
from dataclasses import dataclass

from ldw_rebuild.config import LdwConfig
from ldw_rebuild.hough import ImageLine


@dataclass(frozen=True)
class Point:
    x: float
    y: float


def distance_from_bottom_midline(
    line: ImageLine,
    width: int,
    height: int,
    cfg: LdwConfig,
) -> float:
    slope = line.slope
    if not math.isfinite(slope):
        return float("inf")
    x_mid = width * cfg.midline_x
    y_mid = height
    numerator = abs(slope * x_mid - y_mid + line.y1 - line.x1 * slope)
    return numerator / math.sqrt(slope * slope + 1)


def lane_distance_limit_px(frame_width: int, cfg: LdwConfig) -> float:
    return cfg.lane_max_distance_px * frame_width / cfg.distance_reference_width_px


def select_lane_candidates(
    lines: list[ImageLine],
    frame_width: int,
    frame_height: int,
    cfg: LdwConfig,
    max_distance_px: float | None = None,
) -> tuple[ImageLine | None, ImageLine | None]:
    max_distance = lane_distance_limit_px(frame_width, cfg) if max_distance_px is None else max_distance_px
    left: ImageLine | None = None
    right: ImageLine | None = None

    for line in lines[:100]:
        slope = line.slope
        if not math.isfinite(slope) or abs(slope) < cfg.min_slope:
            continue
        if distance_from_bottom_midline(line, frame_width, frame_height, cfg) >= max_distance:
            continue
        if slope < -cfg.min_slope and (left is None or slope < left.slope):
            left = line
        elif slope > cfg.min_slope and (right is None or slope > right.slope):
            right = line

    return left, right


def line_intersection(a: ImageLine, b: ImageLine) -> Point | None:
    x1, y1, x2, y2 = a.x1, a.y1, a.x2, a.y2
    x3, y3, x4, y4 = b.x1, b.y1, b.x2, b.y2
    den = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(den) < 1e-9:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / den
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / den
    return Point(px, py)


def x_at_y(line: ImageLine, y: float) -> float:
    slope = line.slope
    if not math.isfinite(slope):
        return line.x1
    if abs(slope) < 1e-9:
        return line.x1
    return (y - line.y1) / slope + line.x1


def estimate_missing_lane(
    detected: ImageLine,
    frame_height: int,
    offset_px: int,
    missing_side: str,
    cfg: LdwConfig,
) -> ImageLine:
    if missing_side not in {"left", "right"}:
        raise ValueError("missing_side must be 'left' or 'right'")

    y_top = frame_height * cfg.vanishing_y_assumption_ratio
    y_bottom = frame_height * cfg.bottom_y_ratio
    x_top = x_at_y(detected, y_top)
    x_bottom = x_at_y(detected, y_bottom)
    sign = -1 if missing_side == "left" else 1
    return ImageLine(
        x1=x_top,
        y1=y_top,
        x2=x_bottom + sign * offset_px,
        y2=y_bottom,
        estimated=True,
    )


def line_segment_for_display(line: ImageLine, top_y: float, bottom_y: float) -> ImageLine:
    return ImageLine(
        x1=x_at_y(line, top_y),
        y1=top_y,
        x2=x_at_y(line, bottom_y),
        y2=bottom_y,
        estimated=line.estimated,
    )
