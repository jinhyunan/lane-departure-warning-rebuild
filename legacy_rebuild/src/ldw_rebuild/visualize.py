import cv2
import numpy as np

from ldw_rebuild.config import LdwConfig
from ldw_rebuild.hough import ImageLine
from ldw_rebuild.pipeline import LdwResult


def _to_int_point(x: float, y: float) -> tuple[int, int]:
    return round(x), round(y)


def draw_line(frame: np.ndarray, line: ImageLine, color: tuple[int, int, int]) -> None:
    cv2.line(frame, _to_int_point(line.x1, line.y1), _to_int_point(line.x2, line.y2), color, 3)


def annotate_frame(frame: np.ndarray, result: LdwResult, cfg: LdwConfig) -> np.ndarray:
    annotated = frame.copy()
    for line in result.lanes:
        color = (50, 255, 0) if line.estimated else (255, 0, 0)
        draw_line(annotated, line, color)

    if result.vanishing_point is not None:
        start = _to_int_point(frame.shape[1] * cfg.midline_x, frame.shape[0] * cfg.bottom_y_ratio)
        end = _to_int_point(result.vanishing_point.x, result.vanishing_point.y)
        cv2.line(annotated, start, end, (0, 220, 255), 2)
        cv2.circle(annotated, end, 5, (0, 220, 255), -1)

    if result.warning:
        cv2.putText(
            annotated,
            "Warning!",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.4,
            (0, 0, 255),
            3,
            cv2.LINE_AA,
        )

    return annotated

