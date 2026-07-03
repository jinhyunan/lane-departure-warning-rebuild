from ldw_rebuild.config import LdwConfig


def test_original_defaults_are_preserved():
    cfg = LdwConfig()
    assert cfg.roi_width == 0.80
    assert cfg.roi_height == 0.30
    assert cfg.roi_x == 0.15
    assert cfg.roi_y == 0.60
    assert cfg.min_slope == 0.20
    assert cfg.midline_x == 0.53
    assert cfg.lane_dif == 0.70
    assert cfg.midline_slope == 4.50
    assert cfg.ts_ms == 20
    assert cfg.canny_low == 200
    assert cfg.canny_high == 300
    assert cfg.hough_threshold == 50
    assert cfg.vanishing_y_assumption_ratio == 0.5625
    assert cfg.bottom_y_ratio == 0.99
    assert cfg.missing_lane_pixel_offset == 380
    assert cfg.center_band_ratio == 0.20
    assert cfg.validity_epsilon_px == 10.0
    assert cfg.beta_x == 0.50
    assert cfg.beta_y == 0.01
    assert cfg.lane_max_distance_px == 150.0
    assert cfg.distance_reference_width_px == 640
