"""Localize lane paint at the profile's three evaluation heights."""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

from ldw_modern.ml_adapter import LanePointPrediction, LanePrediction
from ldw_modern.profile_schema import SampleProfile

WIDTH = 192
SIDE_WIDTH = 116
HEIGHT = 108
RADIUS = 5


def row_strips(frame: np.ndarray, profile: SampleProfile):
    """Mirror the right search window so both sides share one set of filters."""
    if frame.shape[:2] != (profile.resolution.height, profile.resolution.width):
        raise ValueError("frame resolution differs from profile")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    small = cv2.resize(gray, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    padded = np.pad(small, ((RADIUS, RADIUS), (0, 0)), mode="edge")
    ratios = profile.golden_evaluation.y_anchors_normalized
    strips = []
    for side in ("left", "right"):
        for name in ("bottom", "mid", "top"):
            row = min(HEIGHT - 1, round(ratios[name] * HEIGHT))
            band = padded[row : row + 2 * RADIUS + 1]
            window = band if side == "left" else band[:, ::-1]
            strips.append(window[:, :SIDE_WIDTH])
    return torch.from_numpy(np.stack(strips)).float() / 255


class RowCNN(nn.Module):
    detector_name = "row_cnn_hybrid"

    def __init__(self):
        super().__init__()
        # Each strip row is an input channel. Convolution slides along the road width.
        self.filters = nn.Sequential(
            nn.Conv1d(2 * RADIUS + 1, 24, 7, padding=3),
            nn.ReLU(),
            nn.Conv1d(24, 16, 5, padding=2),
            nn.ReLU(),
            nn.Conv1d(16, 1, 1),
        )

    def forward(self, strips):
        return self.filters(strips).squeeze(1)

    @torch.inference_mode()
    def predict(self, frame: np.ndarray, profile: SampleProfile) -> LanePrediction:
        scores, bins = self(row_strips(frame, profile)).sigmoid().max(dim=1)
        lanes = []
        for side in range(2):
            start = side * 3
            confidence = float(scores[start : start + 3].min())
            if confidence < 0.5:
                lanes.append(None)
                continue
            points = []
            for index, name in enumerate(("bottom", "mid", "top")):
                col = int(bins[start + index])
                col = WIDTH - 1 - col if side else col
                x = (col + 0.5) * profile.resolution.width / WIDTH - 0.5
                y = profile.golden_evaluation.y_anchors_normalized[name] * profile.resolution.height
                points.append((x, y))
            lanes.append(LanePointPrediction(tuple(points), confidence))
        return LanePrediction(*lanes)


def load_row_cnn(path: Path) -> RowCNN:
    model = RowCNN()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()
