"""Align the previous frame's lane estimates to the current camera view."""

import cv2
import numpy as np

from ldw_modern.front_camera import HEIGHTS, N


def gray_image(frame):
    return cv2.cvtColor(
        cv2.resize(frame, (320, 180), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY
    )


def align(previous, current, prediction):
    h, w = current.shape
    points = (
        np.stack([prediction[:N] * w, np.tile(HEIGHTS, 2) * h], axis=1)
        .astype(np.float32)
        .reshape(-1, 1, 2)
    )
    forward, ok, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(current, previous, forward, None)
    good = (
        (ok.ravel() > 0)
        & (ok_back.ravel() > 0)
        & (np.linalg.norm((points - back)[:, 0], axis=1) < 1.5)
        & (prediction[N:] >= 0.5)
    )
    moved = forward[:, 0] / [w, h]
    out = np.zeros_like(prediction)
    for side in range(2):
        start = side * len(HEIGHTS)
        for j in range(start, start + len(HEIGHTS) - 1):
            if not (good[j] and good[j + 1]):
                continue
            x1, y1 = moved[j]
            x2, y2 = moved[j + 1]
            if y2 <= y1 or min(x1, x2) < 0 or max(x1, x2) > 1:
                continue
            indices = np.flatnonzero((HEIGHTS >= y1) & (HEIGHTS <= y2))
            out[start + indices] = x1 + (HEIGHTS[indices] - y1) * (x2 - x1) / (y2 - y1)
            out[N + start + indices] = min(prediction[N + j], prediction[N + j + 1])
    return out


def fuse(current, prior, weight):
    out = current.copy()
    supported = prior[..., N:] >= 0.5
    alpha = weight * prior[..., N:] * supported
    out[..., :N] = (1 - alpha) * current[..., :N] + alpha * prior[..., :N]
    out[..., N:] = (1 - alpha) * current[..., N:] + alpha * prior[..., N:]
    return out
