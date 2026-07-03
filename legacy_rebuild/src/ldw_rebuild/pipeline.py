from dataclasses import dataclass

import numpy as np

from ldw_rebuild.config import LdwConfig
from ldw_rebuild.filtering import VanishingPointFilter
from ldw_rebuild.geometry import (
    Point,
    estimate_missing_lane,
    line_intersection,
    line_segment_for_display,
)
from ldw_rebuild.hough import ImageLine, convert_hough_lines, hough_lines
from ldw_rebuild.preprocess import canny_edges, compute_roi_rect, crop_roi, sobel_x, to_gray
from ldw_rebuild.warning import WarningState, update_warning


@dataclass(frozen=True)
class LdwResult:
    lanes: list[ImageLine]
    vanishing_point: Point | None
    warning: bool
    edges: np.ndarray
    raw_lines: list[ImageLine]
    filter_valid: bool


class LdwPipeline:
    def __init__(self, cfg: LdwConfig | None = None) -> None:
        self.cfg = cfg or LdwConfig()
        self.warning_state = WarningState()
        self.vanishing_filter = VanishingPointFilter()

    def process_frame(self, frame: np.ndarray) -> LdwResult:
        frame_height, frame_width = frame.shape[:2]
        gray = to_gray(frame)
        roi = compute_roi_rect(frame.shape, self.cfg)
        roi_gray = crop_roi(gray, roi)
        sobel = sobel_x(roi_gray)
        edges = canny_edges(sobel, self.cfg)

        raw_lines = convert_hough_lines(hough_lines(edges, self.cfg), roi)
        left, right = self._select_lanes(raw_lines, frame_width, frame_height)
        lanes, warning_lanes, vanishing_point = self._resolve_lane_geometry(left, right, frame_height)

        filter_valid = False
        if vanishing_point is not None:
            vanishing_point, filter_valid = self.vanishing_filter.update(
                vanishing_point,
                beta_x=self.cfg.beta_x,
                beta_y=self.cfg.beta_y,
                epsilon=self.cfg.validity_epsilon_px,
                ts_ms=self.cfg.ts_ms,
            )
            warning = update_warning(
                self.warning_state,
                vanishing_point,
                warning_lanes,
                frame_width,
                frame_height,
                self.cfg,
            )
        else:
            self.warning_state.consecutive_warning_frames = 0
            warning = False

        return LdwResult(
            lanes=lanes,
            vanishing_point=vanishing_point,
            warning=warning,
            edges=edges,
            raw_lines=raw_lines,
            filter_valid=filter_valid,
        )

    def _select_lanes(
        self,
        raw_lines: list[ImageLine],
        frame_width: int,
        frame_height: int,
    ) -> tuple[ImageLine | None, ImageLine | None]:
        from ldw_rebuild.geometry import select_lane_candidates

        return select_lane_candidates(raw_lines, frame_width, frame_height, self.cfg)

    def _resolve_lane_geometry(
        self,
        left: ImageLine | None,
        right: ImageLine | None,
        frame_height: int,
    ) -> tuple[list[ImageLine], list[ImageLine], Point | None]:
        bottom_y = frame_height * self.cfg.bottom_y_ratio

        if left is not None and right is not None:
            vanishing = line_intersection(left, right)
            if vanishing is None:
                return [left, right], [left, right], None
            display_left = line_segment_for_display(left, vanishing.y, bottom_y)
            display_right = line_segment_for_display(right, vanishing.y, bottom_y)
            return [display_left, display_right], [left, right], vanishing

        if left is not None:
            estimated = estimate_missing_lane(
                left,
                frame_height,
                self.cfg.missing_lane_pixel_offset,
                "right",
                self.cfg,
            )
            detected = line_segment_for_display(left, estimated.y1, bottom_y)
            return [detected, estimated], [left], Point(estimated.x1, estimated.y1)

        if right is not None:
            estimated = estimate_missing_lane(
                right,
                frame_height,
                self.cfg.missing_lane_pixel_offset,
                "left",
                self.cfg,
            )
            detected = line_segment_for_display(right, estimated.y1, bottom_y)
            return [detected, estimated], [right], Point(estimated.x1, estimated.y1)

        return [], [], None
