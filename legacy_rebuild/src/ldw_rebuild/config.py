from dataclasses import dataclass


@dataclass(frozen=True)
class LdwConfig:
    roi_width: float = 0.80
    roi_height: float = 0.30
    roi_x: float = 0.15
    roi_y: float = 0.60
    min_slope: float = 0.20
    midline_x: float = 0.53
    lane_dif: float = 0.70
    midline_slope: float = 4.50
    ts_ms: int = 20
    canny_low: int = 200
    canny_high: int = 300
    hough_threshold: int = 50
    vanishing_y_assumption_ratio: float = 0.5625
    bottom_y_ratio: float = 0.99
    missing_lane_pixel_offset: int = 380
    center_band_ratio: float = 0.20
    validity_epsilon_px: float = 10.0
    beta_x: float = 0.50
    beta_y: float = 0.01
    lane_max_distance_px: float = 150.0
    distance_reference_width_px: int = 640
