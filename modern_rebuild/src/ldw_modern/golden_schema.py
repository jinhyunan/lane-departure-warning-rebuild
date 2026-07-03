from __future__ import annotations

from dataclasses import dataclass

from ldw_modern.profile_schema import FrameInterval, GoldenEvaluation, GoldenTolerance, LaneAnchors


GoldenPass = str


@dataclass(frozen=True)
class GoldenSample:
    frame_index: int
    timestamp_sec: float
    sampling_type: str


def tolerance_px(width: int, config: GoldenTolerance, anchor: str) -> float:
    del anchor
    return round(max(config.min_px, min(float(width) * config.x_ratio, config.max_px)), 6)


def classify_lane_fit(
    predicted: LaneAnchors,
    golden: LaneAnchors,
    width: int,
    config: GoldenEvaluation,
) -> GoldenPass:
    base_tolerance = tolerance_px(width, config.tolerance, "bottom")
    bottom_ok = abs(predicted.bottom_x - golden.bottom_x) <= base_tolerance
    mid_ok = abs(predicted.mid_x - golden.mid_x) <= base_tolerance
    top_error = abs(predicted.top_x - golden.top_x)
    top_strict_ok = top_error <= base_tolerance
    top_usable_ok = top_error <= base_tolerance * config.tolerance.top_relaxed_multiplier

    if bottom_ok and mid_ok and top_strict_ok:
        return "strict_pass"
    if bottom_ok and mid_ok and top_usable_ok:
        return "usable_pass"
    return "fail"


def generate_hybrid_frame_indices(
    usable_clip: FrameInterval | None,
    case_interval: FrameInterval | None,
    uniform_count: int = 5,
    case_count: int = 5,
) -> list[GoldenSample]:
    if usable_clip is None or case_interval is None:
        raise ValueError("usable_clip and case_interval are required for hybrid sampling")

    uniform = _samples_from_interval(usable_clip, uniform_count, "uniform")
    case_focused = _samples_from_interval(case_interval, case_count, "case_focused")
    return uniform + case_focused


def _samples_from_interval(
    interval: FrameInterval,
    count: int,
    sampling_type: str,
) -> list[GoldenSample]:
    frames = _linspace_int(interval.start_frame, interval.end_frame, count)
    timestamps = _linspace_float(interval.start_time_sec, interval.end_time_sec, count)
    return [
        GoldenSample(frame_index=frame, timestamp_sec=timestamp, sampling_type=sampling_type)
        for frame, timestamp in zip(frames, timestamps, strict=True)
    ]


def _linspace_int(start: int, end: int, count: int) -> list[int]:
    if count <= 0:
        return []
    if count == 1:
        return [start]
    step = (end - start) / float(count - 1)
    return [int(round(start + step * index)) for index in range(count)]


def _linspace_float(start: float, end: float, count: int) -> list[float]:
    if count <= 0:
        return []
    if count == 1:
        return [start]
    step = (end - start) / float(count - 1)
    return [round(start + step * index, 6) for index in range(count)]
