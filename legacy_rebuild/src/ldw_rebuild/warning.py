import math
from dataclasses import dataclass

from ldw_rebuild.config import LdwConfig
from ldw_rebuild.geometry import Point
from ldw_rebuild.hough import ImageLine


@dataclass
class WarningState:
    consecutive_warning_frames: int = 0


def direction_slope(
    vanishing_point: Point,
    frame_width: int,
    frame_height: int,
    cfg: LdwConfig,
) -> float:
    baseline_x = frame_width * cfg.midline_x
    dx = baseline_x - vanishing_point.x
    if abs(dx) < 1e-9:
        return float("inf")
    return (frame_height - vanishing_point.y) / dx


def lane_in_center_band(line: ImageLine, frame_width: int, cfg: LdwConfig) -> bool:
    center = frame_width * cfg.midline_x
    half_band = frame_width * cfg.center_band_ratio
    return (
        center - half_band <= line.x1 <= center + half_band
        and center - half_band <= line.x2 <= center + half_band
    )


def update_warning(
    state: WarningState,
    vanishing_point: Point,
    lanes: list[ImageLine],
    frame_width: int,
    frame_height: int,
    cfg: LdwConfig,
) -> bool:
    slope = direction_slope(vanishing_point, frame_width, frame_height, cfg)
    slope_alarm = math.isfinite(slope) and abs(slope) < cfg.midline_slope
    center_alarm = any(lane_in_center_band(line, frame_width, cfg) for line in lanes)
    if slope_alarm or center_alarm:
        state.consecutive_warning_frames += 1
    else:
        state.consecutive_warning_frames = 0
    return state.consecutive_warning_frames > 1

