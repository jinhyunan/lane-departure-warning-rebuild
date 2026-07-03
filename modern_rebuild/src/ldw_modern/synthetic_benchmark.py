from __future__ import annotations

import csv
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from ldw_modern.source_registry import REQUIRED_COLUMNS


SUPPORTED_RESOLUTION = (960, 540)
MIN_FRAME_COUNT = 10

CASE_NAMES = (
    "clear_baseline",
    "straight_highway",
    "curve",
    "shadow",
    "night_or_low_light",
    "dazzle_or_glare",
    "weak_or_no_line",
    "road_edge_distractor",
    "urban_complex",
    "legacy_anchor",
)


@dataclass(frozen=True)
class SyntheticSampleSpec:
    sample_id: str
    primary_case: str
    left_bottom_x: int
    left_top_x: int
    right_bottom_x: int
    right_top_x: int
    drift_amplitude: float
    phase: float
    curvature: float
    lane_width_range: tuple[int, int]
    effects: tuple[str, ...]


@dataclass(frozen=True)
class GenerationConfig:
    width: int = 960
    height: int = 540
    fps: float = 30.0
    frame_count: int = 240


SYNTHETIC_SPECS: tuple[SyntheticSampleSpec, ...] = (
    SyntheticSampleSpec("syn_clear_01", "clear_baseline", 220, 393, 740, 567, 0, 0.0, 0, (500, 540), ("bright",)),
    SyntheticSampleSpec("syn_clear_02", "clear_baseline", 230, 398, 730, 562, 4, 0.5, 0, (480, 530), ("bright",)),
    SyntheticSampleSpec("syn_straight_01", "straight_highway", 215, 390, 745, 570, 2, 1.0, 0, (510, 550), ("straight",)),
    SyntheticSampleSpec("syn_straight_02", "straight_highway", 235, 405, 725, 555, 3, 2.0, 0, (470, 520), ("straight",)),
    SyntheticSampleSpec("syn_curve_01", "curve", 225, 410, 735, 590, 2, 0.0, 34, (490, 540), ("curve",)),
    SyntheticSampleSpec("syn_curve_02", "curve", 215, 375, 745, 545, 2, 1.2, -30, (510, 560), ("curve",)),
    SyntheticSampleSpec("syn_shadow_01", "shadow", 220, 393, 740, 567, 3, 0.0, 0, (500, 540), ("shadow",)),
    SyntheticSampleSpec("syn_shadow_02", "shadow", 225, 397, 735, 563, 3, 1.4, 8, (490, 530), ("shadow", "low_contrast")),
    SyntheticSampleSpec("syn_night_01", "night_or_low_light", 220, 393, 740, 567, 2, 0.8, 0, (500, 540), ("night",)),
    SyntheticSampleSpec("syn_night_02", "night_or_low_light", 230, 405, 730, 555, 2, 1.8, 10, (480, 530), ("night", "noise")),
    SyntheticSampleSpec("syn_glare_01", "dazzle_or_glare", 220, 393, 740, 567, 0, 0.0, 0, (500, 540), ("glare",)),
    SyntheticSampleSpec("syn_glare_02", "dazzle_or_glare", 230, 400, 730, 560, 2, 2.4, -8, (480, 530), ("glare", "right_flare")),
    SyntheticSampleSpec("syn_weak_01", "weak_or_no_line", 220, 393, 740, 567, 2, 0.3, 0, (500, 540), ("weak", "broken_left")),
    SyntheticSampleSpec("syn_weak_02", "weak_or_no_line", 225, 397, 735, 563, 2, 1.1, 0, (490, 530), ("weak", "missing_right_case")),
    SyntheticSampleSpec("syn_road_edge_01", "road_edge_distractor", 220, 393, 740, 567, 0, 0.0, 0, (500, 540), ("road_edge",)),
    SyntheticSampleSpec("syn_road_edge_02", "road_edge_distractor", 230, 400, 730, 560, 2, 0.7, 6, (480, 530), ("road_edge", "bright_shoulder")),
    SyntheticSampleSpec("syn_urban_01", "urban_complex", 220, 393, 740, 567, 4, 1.7, 0, (500, 540), ("urban",)),
    SyntheticSampleSpec("syn_urban_02", "urban_complex", 235, 405, 725, 555, 4, 2.7, -12, (470, 520), ("urban", "intersection")),
    SyntheticSampleSpec("syn_legacy_udacity_like_01", "legacy_anchor", 210, 500, 815, 545, 2, 0.0, 0, (580, 630), ("legacy_udacity_like",)),
    SyntheticSampleSpec("syn_legacy_tusimple_like_01", "legacy_anchor", 225, 395, 735, 565, 1, 0.0, 0, (490, 530), ("legacy_tusimple_like",)),
)


def generate_manifest(specs: Iterable[SyntheticSampleSpec]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for spec in specs:
        row = {column: "" for column in REQUIRED_COLUMNS}
        row.update(
            {
                "sample_id": spec.sample_id,
                "dataset": "Synthetic",
                "primary_case": spec.primary_case,
                "secondary_cases": "|".join(spec.effects),
                "source_url": "generated://ldw_modern.synthetic_benchmark",
                "license": "generated-for-portfolio",
                "download_mode": "generated",
                "local_path": f"data/samples/{spec.sample_id}.mp4",
                "profile_path": f"data/profiles/{spec.sample_id}.json",
                "publish_policy": "generated-local-video",
                "target_status": "generated",
                "notes": "Deterministic synthetic benchmark sample; video is regenerated locally.",
            }
        )
        rows.append(row)
    return rows


def write_synthetic_benchmark(
    *,
    samples_dir: Path,
    profiles_dir: Path,
    manifest_path: Path,
    config: GenerationConfig = GenerationConfig(),
) -> None:
    validate_generation_config(config)
    samples_dir.mkdir(parents=True, exist_ok=True)
    profiles_dir.mkdir(parents=True, exist_ok=True)
    for spec in SYNTHETIC_SPECS:
        write_synthetic_sample(spec, samples_dir=samples_dir, profiles_dir=profiles_dir, config=config)
    _write_manifest_csv(manifest_path, generate_manifest(SYNTHETIC_SPECS))


def write_synthetic_sample(
    spec: SyntheticSampleSpec,
    *,
    samples_dir: Path,
    profiles_dir: Path,
    config: GenerationConfig = GenerationConfig(),
) -> Path:
    validate_generation_config(config)
    samples_dir.mkdir(parents=True, exist_ok=True)
    profiles_dir.mkdir(parents=True, exist_ok=True)
    video_path = samples_dir / f"{spec.sample_id}.mp4"
    profile_path = profiles_dir / f"{spec.sample_id}.json"
    _write_video(video_path, spec, config)
    profile_path.write_text(
        json.dumps(_profile_dict(spec, config), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    return profile_path


def validate_generation_config(config: GenerationConfig) -> None:
    if (config.width, config.height) != SUPPORTED_RESOLUTION:
        raise ValueError("synthetic benchmark currently supports only 960x540 geometry")
    if config.fps <= 0:
        raise ValueError("fps must be positive")
    if config.frame_count < MIN_FRAME_COUNT:
        raise ValueError(f"frame_count must be at least {MIN_FRAME_COUNT}")


def render_frame(spec: SyntheticSampleSpec, frame_index: int, config: GenerationConfig) -> np.ndarray:
    validate_generation_config(config)
    if not 0 <= frame_index < config.frame_count:
        raise ValueError("frame_index must be within the configured clip range")
    rng = np.random.default_rng(_seed_for(spec.sample_id, frame_index))
    frame = np.full((config.height, config.width, 3), (58, 58, 58), dtype=np.uint8)
    _draw_road(frame, config)
    if "night" in spec.effects:
        frame[:] = np.clip(frame.astype(np.float32) * 0.34, 0, 255).astype(np.uint8)
        _draw_headlight_cone(frame, config)

    if "urban" in spec.effects:
        _draw_urban_clutter(frame, config)

    lane_alpha = 0.35 if "weak" in spec.effects else 1.0
    if "low_contrast" in spec.effects:
        lane_alpha = min(lane_alpha, 0.55)
    draw_left, draw_right = _lane_visibility(spec, frame_index, config)
    if draw_left:
        _draw_lane(frame, spec, frame_index, config, side="left", alpha=lane_alpha)
    if draw_right:
        _draw_lane(frame, spec, frame_index, config, side="right", alpha=lane_alpha)
    if "road_edge" in spec.effects:
        _draw_road_edge(frame, spec, config)

    if "shadow" in spec.effects and _inside_case_interval(frame_index, config):
        _apply_shadow(frame, frame_index, config)
    if "glare" in spec.effects and _inside_case_interval(frame_index, config):
        _apply_glare(frame, config, right_side="right_flare" in spec.effects)
    if "noise" in spec.effects:
        noise = rng.normal(0, 8, frame.shape).astype(np.int16)
        frame[:] = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return frame


def _profile_dict(spec: SyntheticSampleSpec, config: GenerationConfig) -> dict:
    usable_start = 0
    usable_end = config.frame_count - 1
    case_start, case_end = _case_interval(config)
    return {
        "sample_id": spec.sample_id,
        "profile_id": f"{spec.sample_id}_profile",
        "video_path": f"data/samples/{spec.sample_id}.mp4",
        "resolution": {"width": config.width, "height": config.height},
        "roi_policy": {
            "type": "trapezoid",
            "points_normalized": {
                "bottom_left": [0.08, 0.95],
                "bottom_right": [0.95, 0.95],
                "top_left": [0.42, 0.58],
                "top_right": [0.58, 0.58],
            },
        },
        "expected_geometry": {
            "lane_width_bottom_px_range": list(spec.lane_width_range),
            "vanishing_y_px_range": [200, 320],
        },
        "golden_evaluation": {
            "y_anchors_normalized": {"bottom": 0.92, "mid": 0.76, "top": 0.60},
            "tolerance": {
                "x_ratio": 0.03,
                "min_px": 18,
                "max_px": 35,
                "top_relaxed_multiplier": 1.5,
            },
        },
        "usable_clip": {
            "start_frame": usable_start,
            "end_frame": usable_end,
            "start_time_sec": round(usable_start / config.fps, 6),
            "end_time_sec": round(usable_end / config.fps, 6),
            "reason": "Generated synthetic clip is fully usable.",
        },
        "case_interval": {
            "start_frame": case_start,
            "end_frame": case_end,
            "start_time_sec": round(case_start / config.fps, 6),
            "end_time_sec": round(case_end / config.fps, 6),
            "reason": f"Synthetic case interval for {spec.primary_case}.",
        },
        "golden_sampling": {
            "strategy": "hybrid",
            "uniform_count": 5,
            "case_focused_count": 5,
            "case_focused_rule": "uniform_within_case_interval",
        },
        "golden_frames": _golden_frames(spec, config),
    }


def _golden_frames(spec: SyntheticSampleSpec, config: GenerationConfig) -> list[dict]:
    frames: list[dict] = []
    for frame_index in _linspace_int(0, config.frame_count - 1, 5):
        frames.append(_golden_frame(spec, config, frame_index, "uniform"))
    case_start, case_end = _case_interval(config)
    for frame_index in _linspace_int(case_start, case_end, 5):
        frames.append(_golden_frame(spec, config, frame_index, "case_focused"))
    return frames


def _golden_frame(
    spec: SyntheticSampleSpec,
    config: GenerationConfig,
    frame_index: int,
    sampling_type: str,
) -> dict:
    left_visible, right_visible = _lane_visibility(spec, frame_index, config)
    return {
        "frame_index": frame_index,
        "timestamp_sec": round(frame_index / config.fps, 6),
        "sampling_type": sampling_type,
        "primary_case": spec.primary_case,
        "scene_tags": _scene_tags(spec, left_visible=left_visible, right_visible=right_visible),
        "left_lane": _lane_anchors(spec, frame_index, config, "left"),
        "right_lane": _lane_anchors(spec, frame_index, config, "right"),
        "notes": (
            f"Synthetic {spec.primary_case} frame generated from deterministic geometry; "
            f"rendered visibility left={left_visible} right={right_visible}."
        ),
    }


def _lane_anchors(
    spec: SyntheticSampleSpec,
    frame_index: int,
    config: GenerationConfig,
    side: str,
) -> dict[str, int]:
    anchors = {}
    for name, y_ratio in (("bottom_x", 0.92), ("mid_x", 0.76), ("top_x", 0.60)):
        y_value = round(config.height * y_ratio)
        anchors[name] = round(_lane_x_at_y(spec, frame_index, config, side, y_value))
    return anchors


def _lane_x_at_y(
    spec: SyntheticSampleSpec,
    frame_index: int,
    config: GenerationConfig,
    side: str,
    y_value: float,
) -> float:
    bottom_y = config.height * 0.92
    top_y = config.height * 0.60
    t = (bottom_y - y_value) / (bottom_y - top_y)
    shift = spec.drift_amplitude * math.sin(2.0 * math.pi * frame_index / config.frame_count + spec.phase)
    curve = spec.curvature * t * (1.0 - t)
    if side == "left":
        return spec.left_bottom_x + shift + (spec.left_top_x - spec.left_bottom_x) * t + curve
    return spec.right_bottom_x + shift + (spec.right_top_x - spec.right_bottom_x) * t - curve


def _write_video(video_path: Path, spec: SyntheticSampleSpec, config: GenerationConfig) -> None:
    validate_generation_config(config)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(
        str(video_path),
        fourcc,
        config.fps,
        (config.width, config.height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not open video writer for {video_path}")
    try:
        for frame_index in range(config.frame_count):
            writer.write(render_frame(spec, frame_index, config))
    finally:
        writer.release()
    _verify_video_file(video_path, config)


def _verify_video_file(video_path: Path, config: GenerationConfig) -> None:
    capture = cv2.VideoCapture(str(video_path))
    try:
        if not capture.isOpened():
            raise RuntimeError(f"generated video is not readable: {video_path}")
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if frame_count > 0 and frame_count != config.frame_count:
            raise RuntimeError(
                f"generated video frame count mismatch for {video_path}: "
                f"expected {config.frame_count}, got {frame_count}"
            )
        ok, frame = capture.read()
        if not ok or frame is None:
            raise RuntimeError(f"generated video has no readable frames: {video_path}")
        if frame.shape[:2] != (config.height, config.width):
            raise RuntimeError(
                f"generated video resolution mismatch for {video_path}: "
                f"expected {(config.height, config.width)}, got {frame.shape[:2]}"
            )
    finally:
        capture.release()


def _draw_road(frame: np.ndarray, config: GenerationConfig) -> None:
    road = np.array(
        [
            (round(config.width * 0.04), config.height),
            (round(config.width * 0.96), config.height),
            (round(config.width * 0.60), round(config.height * 0.58)),
            (round(config.width * 0.40), round(config.height * 0.58)),
        ],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [road], (72, 72, 72))


def _draw_lane(
    frame: np.ndarray,
    spec: SyntheticSampleSpec,
    frame_index: int,
    config: GenerationConfig,
    side: str,
    alpha: float,
) -> None:
    ys = np.linspace(config.height * 0.60, config.height * 0.92, 16)
    points = np.array(
        [(round(_lane_x_at_y(spec, frame_index, config, side, y)), round(y)) for y in ys],
        dtype=np.int32,
    )
    color = (0, 225, 225) if side == "left" else (245, 245, 245)
    overlay = frame.copy()
    if side == "left" and "straight" in spec.effects:
        for start in range(0, len(points) - 1, 3):
            cv2.line(overlay, tuple(points[start]), tuple(points[start + 1]), color, 8)
    else:
        cv2.polylines(overlay, [points], isClosed=False, color=color, thickness=8)
    cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, dst=frame)


def _draw_road_edge(frame: np.ndarray, spec: SyntheticSampleSpec, config: GenerationConfig) -> None:
    del spec
    points = np.array([(890, round(config.height * 0.92)), (570, round(config.height * 0.60))])
    cv2.line(frame, tuple(points[0]), tuple(points[1]), (185, 185, 185), 5)


def _draw_urban_clutter(frame: np.ndarray, config: GenerationConfig) -> None:
    for y_offset in range(0, 5):
        y = round(config.height * 0.80) + y_offset * 18
        cv2.rectangle(frame, (260, y), (700, y + 8), (210, 210, 210), -1)
    cv2.rectangle(frame, (95, 330), (170, 455), (35, 35, 120), -1)
    cv2.rectangle(frame, (770, 340), (835, 500), (35, 90, 35), -1)
    cv2.rectangle(frame, (815, 210), (845, 330), (210, 210, 210), -1)


def _draw_headlight_cone(frame: np.ndarray, config: GenerationConfig) -> None:
    cone = np.array([(300, config.height), (660, config.height), (545, 320), (415, 320)], dtype=np.int32)
    overlay = frame.copy()
    cv2.fillPoly(overlay, [cone], (82, 82, 72))
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, dst=frame)


def _apply_shadow(frame: np.ndarray, frame_index: int, config: GenerationConfig) -> None:
    overlay = frame.copy()
    shift = (frame_index * 9) % config.width
    for base in (-360, -120, 120, 360):
        x = base + shift
        polygon = np.array(
            [(x, 300), (x + 120, 300), (x + 280, config.height), (x + 120, config.height)],
            dtype=np.int32,
        )
        cv2.fillPoly(overlay, [polygon], (20, 20, 20))
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, dst=frame)


def _apply_glare(frame: np.ndarray, config: GenerationConfig, right_side: bool) -> None:
    center = (round(config.width * (0.68 if right_side else 0.50)), round(config.height * 0.40))
    overlay = np.zeros_like(frame)
    for radius, value in ((150, 42), (95, 74), (45, 112)):
        cv2.circle(overlay, center, radius, (value, value, value), -1)
    frame[:] = np.clip(frame.astype(np.int16) + overlay.astype(np.int16), 0, 255).astype(np.uint8)


def _scene_tags(
    spec: SyntheticSampleSpec,
    *,
    left_visible: bool,
    right_visible: bool,
) -> list[str]:
    tags = [spec.primary_case]
    if left_visible and right_visible and "weak" not in spec.effects:
        tags.append("clear_lane_visible")
    if spec.primary_case == "road_edge_distractor":
        tags.append("right_road_edge_distractor")
    if spec.primary_case == "weak_or_no_line":
        tags.append("weak_marking")
    if not left_visible:
        tags.extend(["left_lane_not_rendered", "fallback_expected"])
    if not right_visible:
        tags.extend(["right_lane_not_rendered", "fallback_expected"])
    return list(dict.fromkeys(tags))


def _lane_visibility(
    spec: SyntheticSampleSpec,
    frame_index: int,
    config: GenerationConfig,
) -> tuple[bool, bool]:
    left_visible = not ("broken_left" in spec.effects and frame_index % 32 in range(12, 22))
    right_visible = not (
        "missing_right_case" in spec.effects and _inside_case_interval(frame_index, config)
    )
    return left_visible, right_visible


def _case_interval(config: GenerationConfig) -> tuple[int, int]:
    last_frame = max(0, config.frame_count - 1)
    start = min(round(config.frame_count * 0.25), last_frame)
    end = min(round(config.frame_count * 0.75), last_frame)
    return start, max(start, end)


def _inside_case_interval(frame_index: int, config: GenerationConfig) -> bool:
    start, end = _case_interval(config)
    return start <= frame_index <= end


def _linspace_int(start: int, end: int, count: int) -> list[int]:
    if count <= 0:
        return []
    if count == 1:
        return [start]
    step = (end - start) / float(count - 1)
    return [int(round(start + step * index)) for index in range(count)]


def _write_manifest_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(REQUIRED_COLUMNS))
        writer.writeheader()
        writer.writerows(rows)


def _seed_for(sample_id: str, frame_index: int) -> int:
    digest = hashlib.sha256(f"{sample_id}:{frame_index}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)
