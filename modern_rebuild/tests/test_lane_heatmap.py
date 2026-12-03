import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from ldw_modern.front_camera import N
from ldw_modern.lane_flow import fuse
from ldw_modern.lane_heatmap import WIDTH, LaneHeatmap


def test_position_bins_and_missing_class_are_decoded_separately():
    logits = torch.full((1, N, WIDTH // 2 + 1), -25.0)
    logits[:, :, 24] = 20.0
    logits[:, 0, -1] = 40.0
    coords, confidence = LaneHeatmap().decode(logits).chunk(2, dim=1)
    torch.testing.assert_close(coords, torch.full_like(coords, 0.25))
    assert confidence[0, 0] < 0.01
    assert confidence[0, 1] > 0.99


def test_unsupported_prior_cannot_move_current_lane():
    current = np.full(2 * N, 0.8, dtype=np.float32)
    missing = np.zeros_like(current)
    np.testing.assert_array_equal(fuse(current, missing, 1), current)
