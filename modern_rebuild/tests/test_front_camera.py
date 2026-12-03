import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from ldw_modern.front_camera import N, SingleFrame, Temporal, track


def test_untrained_temporal_correction_preserves_current_prediction():
    current_model = SingleFrame()
    temporal = Temporal(current_model)
    x = torch.randn(2, 4, 512, 4, 7)
    with torch.no_grad():
        torch.testing.assert_close(temporal(x), current_model(x[:, -1]))


def test_tracking_extrapolation_is_bounded_and_requires_history_support():
    seq = torch.zeros(1, 4, 2 * N)
    seq[:, -3, :N] = 0.1
    seq[:, -2, :N] = 0.5
    seq[:, -1, :N] = 0.7
    seq[:, :, N:] = 1
    torch.testing.assert_close(track(seq, 1)[:, :N], torch.full((1, N), 0.54))
    seq[:, -2, N:] = 0
    torch.testing.assert_close(track(seq, 0.5)[:, :N], seq[:, -1, :N])
