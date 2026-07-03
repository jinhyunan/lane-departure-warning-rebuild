import cv2
import numpy as np

from ldw_rebuild.config import LdwConfig
from ldw_rebuild.types import Rect


def compute_roi_rect(frame_shape: tuple[int, ...], cfg: LdwConfig) -> Rect:
    height, width = frame_shape[:2]
    return Rect(
        x=int(width * cfg.roi_x),
        y=int(height * cfg.roi_y),
        width=int(width * cfg.roi_width),
        height=int(height * cfg.roi_height),
    )


def to_gray(frame: np.ndarray) -> np.ndarray:
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def crop_roi(gray: np.ndarray, rect: Rect) -> np.ndarray:
    return gray[rect.y : rect.y + rect.height, rect.x : rect.x + rect.width]


def sobel_x(roi_gray: np.ndarray) -> np.ndarray:
    grad = cv2.Sobel(roi_gray, cv2.CV_16S, 1, 0, ksize=3)
    return cv2.convertScaleAbs(grad)


def canny_edges(sobel: np.ndarray, cfg: LdwConfig) -> np.ndarray:
    return cv2.Canny(sobel, cfg.canny_low, cfg.canny_high, apertureSize=3)

