from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Resolution:
    width: int
    height: int


@dataclass(frozen=True)
class RoiPolicy:
    type: str
    points_normalized: dict[str, tuple[float, float]]


@dataclass(frozen=True)
class ExpectedGeometry:
    lane_width_bottom_px_range: tuple[int, int]
    vanishing_y_px_range: tuple[int, int]


@dataclass(frozen=True)
class GoldenTolerance:
    x_ratio: float
    min_px: float
    max_px: float
    top_relaxed_multiplier: float


@dataclass(frozen=True)
class GoldenEvaluation:
    y_anchors_normalized: dict[str, float]
    tolerance: GoldenTolerance


@dataclass(frozen=True)
class FrameInterval:
    start_frame: int
    end_frame: int
    start_time_sec: float
    end_time_sec: float
    reason: str = ""


@dataclass(frozen=True)
class GoldenSampling:
    strategy: str
    uniform_count: int
    case_focused_count: int
    case_focused_rule: str


@dataclass(frozen=True)
class LaneAnchors:
    bottom_x: float
    mid_x: float
    top_x: float

    def with_updates(
        self,
        *,
        bottom_x: float | None = None,
        mid_x: float | None = None,
        top_x: float | None = None,
    ) -> "LaneAnchors":
        return LaneAnchors(
            bottom_x=self.bottom_x if bottom_x is None else bottom_x,
            mid_x=self.mid_x if mid_x is None else mid_x,
            top_x=self.top_x if top_x is None else top_x,
        )


@dataclass(frozen=True)
class GoldenFrame:
    frame_index: int
    timestamp_sec: float
    sampling_type: str
    primary_case: str
    scene_tags: tuple[str, ...]
    left_lane: LaneAnchors
    right_lane: LaneAnchors
    notes: str = ""


@dataclass(frozen=True)
class SampleProfile:
    sample_id: str
    profile_id: str
    video_path: Path
    resolution: Resolution
    roi_policy: RoiPolicy
    expected_geometry: ExpectedGeometry
    golden_evaluation: GoldenEvaluation
    usable_clip: FrameInterval | None
    case_interval: FrameInterval | None
    golden_sampling: GoldenSampling | None
    golden_frames: tuple[GoldenFrame, ...]


def load_profile(path: Path) -> SampleProfile:
    data = json.loads(path.read_text(encoding="utf-8"))
    profile = _profile_from_dict(data)
    validate_profile(profile)
    return profile


def validate_profile(profile: SampleProfile) -> None:
    if profile.resolution.width <= 0 or profile.resolution.height <= 0:
        raise ValueError("resolution width and height must be positive")

    if profile.roi_policy.type != "trapezoid":
        raise ValueError(f"unsupported ROI policy: {profile.roi_policy.type}")
    required_points = {"bottom_left", "bottom_right", "top_left", "top_right"}
    if set(profile.roi_policy.points_normalized) != required_points:
        raise ValueError("trapezoid ROI must define bottom/top left/right points")
    for point_name, (x_value, y_value) in profile.roi_policy.points_normalized.items():
        if not 0.0 <= x_value <= 1.0 or not 0.0 <= y_value <= 1.0:
            raise ValueError(f"normalized ROI point {point_name} must be within [0, 1]")

    _validate_range(profile.expected_geometry.lane_width_bottom_px_range, "lane width")
    _validate_range(profile.expected_geometry.vanishing_y_px_range, "vanishing y")

    if set(profile.golden_evaluation.y_anchors_normalized) != {"bottom", "mid", "top"}:
        raise ValueError("golden evaluation must define bottom, mid, and top anchors")
    anchors = profile.golden_evaluation.y_anchors_normalized
    if any(not 0.0 <= value <= 1.0 for value in anchors.values()):
        raise ValueError("golden y anchors must be normalized within [0, 1]")
    if not anchors["top"] < anchors["mid"] < anchors["bottom"]:
        raise ValueError("golden y anchors must be ordered top < mid < bottom")

    tolerance = profile.golden_evaluation.tolerance
    if tolerance.x_ratio <= 0 or tolerance.min_px <= 0 or tolerance.max_px <= 0:
        raise ValueError("golden tolerance values must be positive")
    if tolerance.min_px > tolerance.max_px:
        raise ValueError("golden tolerance min_px must be <= max_px")
    if tolerance.top_relaxed_multiplier < 1.0:
        raise ValueError("top relaxed multiplier must be >= 1.0")

    if profile.usable_clip is not None:
        _validate_interval(profile.usable_clip, "usable_clip")
    if profile.case_interval is not None:
        _validate_interval(profile.case_interval, "case_interval")
    if profile.golden_sampling and len(profile.golden_frames) != (
        profile.golden_sampling.uniform_count + profile.golden_sampling.case_focused_count
    ):
        raise ValueError("golden frame count does not match sampling policy")
    if profile.golden_sampling is not None:
        if profile.golden_sampling.strategy != "hybrid":
            raise ValueError("golden sampling strategy must be hybrid")
        if profile.golden_sampling.uniform_count < 0 or profile.golden_sampling.case_focused_count < 0:
            raise ValueError("golden sampling counts must be non-negative")

    seen_keys: set[tuple[int, str]] = set()
    for frame in profile.golden_frames:
        if frame.frame_index < 0 or frame.timestamp_sec < 0:
            raise ValueError("golden frame index and timestamp must be non-negative")
        key = (frame.frame_index, frame.sampling_type)
        if key in seen_keys:
            raise ValueError(f"duplicate golden frame key: {key}")
        seen_keys.add(key)


def _profile_from_dict(data: dict[str, Any]) -> SampleProfile:
    return SampleProfile(
        sample_id=data["sample_id"],
        profile_id=data["profile_id"],
        video_path=Path(data["video_path"]),
        resolution=_resolution(data["resolution"]),
        roi_policy=_roi_policy(data["roi_policy"]),
        expected_geometry=_expected_geometry(data["expected_geometry"]),
        golden_evaluation=_golden_evaluation(data["golden_evaluation"]),
        usable_clip=_optional_interval(data.get("usable_clip")),
        case_interval=_optional_interval(data.get("case_interval")),
        golden_sampling=_optional_sampling(data.get("golden_sampling")),
        golden_frames=tuple(_golden_frame(item) for item in data.get("golden_frames", [])),
    )


def _resolution(data: dict[str, Any]) -> Resolution:
    return Resolution(width=int(data["width"]), height=int(data["height"]))


def _roi_policy(data: dict[str, Any]) -> RoiPolicy:
    points = {
        name: (float(value[0]), float(value[1]))
        for name, value in data["points_normalized"].items()
    }
    return RoiPolicy(type=data["type"], points_normalized=points)


def _expected_geometry(data: dict[str, Any]) -> ExpectedGeometry:
    return ExpectedGeometry(
        lane_width_bottom_px_range=_int_pair(data["lane_width_bottom_px_range"]),
        vanishing_y_px_range=_int_pair(data["vanishing_y_px_range"]),
    )


def _golden_evaluation(data: dict[str, Any]) -> GoldenEvaluation:
    tolerance = data["tolerance"]
    return GoldenEvaluation(
        y_anchors_normalized={
            name: float(value) for name, value in data["y_anchors_normalized"].items()
        },
        tolerance=GoldenTolerance(
            x_ratio=float(tolerance["x_ratio"]),
            min_px=float(tolerance["min_px"]),
            max_px=float(tolerance["max_px"]),
            top_relaxed_multiplier=float(tolerance["top_relaxed_multiplier"]),
        ),
    )


def _optional_interval(data: dict[str, Any] | None) -> FrameInterval | None:
    if data is None:
        return None
    return FrameInterval(
        start_frame=int(data["start_frame"]),
        end_frame=int(data["end_frame"]),
        start_time_sec=float(data["start_time_sec"]),
        end_time_sec=float(data["end_time_sec"]),
        reason=data.get("reason", ""),
    )


def _optional_sampling(data: dict[str, Any] | None) -> GoldenSampling | None:
    if data is None:
        return None
    return GoldenSampling(
        strategy=data["strategy"],
        uniform_count=int(data["uniform_count"]),
        case_focused_count=int(data["case_focused_count"]),
        case_focused_rule=data["case_focused_rule"],
    )


def _golden_frame(data: dict[str, Any]) -> GoldenFrame:
    return GoldenFrame(
        frame_index=int(data["frame_index"]),
        timestamp_sec=float(data["timestamp_sec"]),
        sampling_type=data["sampling_type"],
        primary_case=data["primary_case"],
        scene_tags=tuple(data.get("scene_tags", [])),
        left_lane=_lane_anchors(data["left_lane"]),
        right_lane=_lane_anchors(data["right_lane"]),
        notes=data.get("notes", ""),
    )


def _lane_anchors(data: dict[str, Any]) -> LaneAnchors:
    return LaneAnchors(
        bottom_x=float(data["bottom_x"]),
        mid_x=float(data["mid_x"]),
        top_x=float(data["top_x"]),
    )


def _int_pair(values: list[Any]) -> tuple[int, int]:
    return (int(values[0]), int(values[1]))


def _validate_range(values: tuple[int, int], label: str) -> None:
    if values[0] < 0 or values[1] < 0 or values[0] >= values[1]:
        raise ValueError(f"{label} range must be non-negative and increasing")


def _validate_interval(interval: FrameInterval, label: str) -> None:
    if interval.start_frame < 0 or interval.end_frame < 0:
        raise ValueError(f"{label} interval frames must be non-negative")
    if interval.start_frame > interval.end_frame:
        raise ValueError(f"{label} interval start_frame must be <= end_frame")
    if interval.start_time_sec < 0 or interval.end_time_sec < 0:
        raise ValueError(f"{label} interval times must be non-negative")
    if interval.start_time_sec > interval.end_time_sec:
        raise ValueError(f"{label} interval start_time_sec must be <= end_time_sec")
