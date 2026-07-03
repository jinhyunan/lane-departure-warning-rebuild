from ldw_rebuild.filtering import FadingMemory1D, VanishingPointFilter
from ldw_rebuild.geometry import Point


def test_fading_memory_accepts_close_measurements():
    filt = FadingMemory1D(position=100.0, velocity=0.0)
    position, valid = filt.update(measurement=105.0, beta=0.5, epsilon=10.0, ts_ms=20)
    assert valid is True
    assert 100.0 < position < 105.1


def test_fading_memory_reinitializes_large_outlier():
    filt = FadingMemory1D(position=100.0, velocity=0.0)
    position, valid = filt.update(measurement=150.0, beta=0.5, epsilon=10.0, ts_ms=20)
    assert valid is False
    assert position == 150.0


def test_vanishing_point_filter_tracks_two_axes():
    filt = VanishingPointFilter(initial=Point(320.0, 200.0))
    point, valid = filt.update(Point(325.0, 204.0), beta_x=0.5, beta_y=0.01, epsilon=10, ts_ms=20)
    assert valid is True
    assert 320.0 < point.x < 326.0
    assert 200.0 < point.y < 205.0

