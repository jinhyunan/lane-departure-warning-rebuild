import numpy as np

from ldw_rebuild.config import LdwConfig
from ldw_rebuild.preprocess import canny_edges, compute_roi_rect, crop_roi, sobel_x, to_gray


def test_compute_roi_rect_matches_original_ratios():
    rect = compute_roi_rect((480, 640, 3), LdwConfig())
    assert rect.x == 96
    assert rect.y == 288
    assert rect.width == 512
    assert rect.height == 144


def test_preprocess_outputs_single_channel_images():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[350:430, 300:306] = 255
    cfg = LdwConfig()
    gray = to_gray(frame)
    roi = crop_roi(gray, compute_roi_rect(frame.shape, cfg))
    sobel = sobel_x(roi)
    edges = canny_edges(sobel, cfg)
    assert gray.shape == (480, 640)
    assert roi.shape == (144, 512)
    assert sobel.shape == roi.shape
    assert edges.shape == roi.shape
    assert edges.dtype == np.uint8

