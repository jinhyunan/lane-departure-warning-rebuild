from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import cv2
import pytest

from ldw_modern.profile_schema import load_profile
from ldw_modern.synthetic_benchmark import (
    CASE_NAMES,
    GenerationConfig,
    SYNTHETIC_SPECS,
    generate_manifest,
    render_frame,
    write_synthetic_benchmark,
    write_synthetic_sample,
)


def test_synthetic_specs_cover_20_samples_and_10_cases() -> None:
    assert len(SYNTHETIC_SPECS) == 20
    assert Counter(spec.primary_case for spec in SYNTHETIC_SPECS) == {
        case_name: 2 for case_name in CASE_NAMES
    }
    assert len({spec.sample_id for spec in SYNTHETIC_SPECS}) == 20


def test_generate_manifest_rows_match_synthetic_specs() -> None:
    rows = generate_manifest(SYNTHETIC_SPECS)

    assert len(rows) == 20
    assert rows[0]["sample_id"] == "syn_clear_01"
    assert rows[-1]["sample_id"] == "syn_legacy_tusimple_like_01"
    assert all(row["dataset"] == "Synthetic" for row in rows)
    assert all(row["publish_policy"] == "generated-local-video" for row in rows)
    assert all(row["local_path"].startswith("data/samples/") for row in rows)
    assert all(row["profile_path"].startswith("data/profiles/") for row in rows)


def test_write_synthetic_sample_creates_video_and_valid_profile(tmp_path: Path) -> None:
    samples_dir = tmp_path / "samples"
    profiles_dir = tmp_path / "profiles"
    config = GenerationConfig(frame_count=60, fps=15.0)

    profile_path = write_synthetic_sample(
        SYNTHETIC_SPECS[14],
        samples_dir=samples_dir,
        profiles_dir=profiles_dir,
        config=config,
    )

    video_path = samples_dir / "syn_road_edge_01.mp4"
    assert video_path.exists()
    profile = load_profile(profile_path)
    assert profile.sample_id == "syn_road_edge_01"
    assert len(profile.golden_frames) == 10
    assert {frame.primary_case for frame in profile.golden_frames} == {"road_edge_distractor"}
    assert "right_road_edge_distractor" in profile.golden_frames[5].scene_tags

    capture = cv2.VideoCapture(str(video_path))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == 60
    assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 960
    assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == 540
    capture.release()


def test_default_golden_sampling_matches_portfolio_protocol(tmp_path: Path) -> None:
    profile_path = write_synthetic_sample(
        SYNTHETIC_SPECS[0],
        samples_dir=tmp_path / "samples",
        profiles_dir=tmp_path / "profiles",
    )

    profile = load_profile(profile_path)

    uniform_frames = [
        frame.frame_index for frame in profile.golden_frames if frame.sampling_type == "uniform"
    ]
    case_focused_frames = [
        frame.frame_index
        for frame in profile.golden_frames
        if frame.sampling_type == "case_focused"
    ]
    assert uniform_frames == [0, 60, 120, 179, 239]
    assert case_focused_frames == [60, 90, 120, 150, 180]


def test_weak_or_missing_lane_cases_tag_visibility_without_dropping_geometry(
    tmp_path: Path,
) -> None:
    profile_path = write_synthetic_sample(
        SYNTHETIC_SPECS[13],
        samples_dir=tmp_path / "samples",
        profiles_dir=tmp_path / "profiles",
    )

    profile = load_profile(profile_path)
    hidden_right_frames = [
        frame for frame in profile.golden_frames if "right_lane_not_rendered" in frame.scene_tags
    ]

    assert hidden_right_frames
    assert all("fallback_expected" in frame.scene_tags for frame in hidden_right_frames)
    assert all("clear_lane_visible" not in frame.scene_tags for frame in hidden_right_frames)
    assert all(frame.right_lane.bottom_x > frame.left_lane.bottom_x for frame in hidden_right_frames)


def test_generation_config_rejects_unsupported_geometry_and_too_few_frames(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="frame_count"):
        write_synthetic_sample(
            SYNTHETIC_SPECS[0],
            samples_dir=tmp_path / "samples_a",
            profiles_dir=tmp_path / "profiles_a",
            config=GenerationConfig(frame_count=4),
        )

    with pytest.raises(ValueError, match="960x540"):
        render_frame(SYNTHETIC_SPECS[0], 0, GenerationConfig(width=640, height=360))

    with pytest.raises(ValueError, match="frame_index"):
        render_frame(SYNTHETIC_SPECS[0], 999, GenerationConfig())


def test_write_synthetic_benchmark_creates_manifest_profiles_and_ignored_videos(tmp_path: Path) -> None:
    samples_dir = tmp_path / "samples"
    profiles_dir = tmp_path / "profiles"
    manifest_path = tmp_path / "synthetic_sources.csv"
    config = GenerationConfig(frame_count=12, fps=6.0)

    write_synthetic_benchmark(
        samples_dir=samples_dir,
        profiles_dir=profiles_dir,
        manifest_path=manifest_path,
        config=config,
    )

    with manifest_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 20
    profile_paths = sorted(profiles_dir.glob("syn_*.json"))
    assert len(profile_paths) == 20
    assert {load_profile(profile_path).sample_id for profile_path in profile_paths} == {
        spec.sample_id for spec in SYNTHETIC_SPECS
    }
    video_paths = sorted(samples_dir.glob("syn_*.mp4"))
    assert len(video_paths) == 20
    for video_path in video_paths:
        _assert_readable_video(video_path, frame_count=12)


def _assert_readable_video(path: Path, *, frame_count: int) -> None:
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened()
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == frame_count
        ok, frame = capture.read()
        assert ok
        assert frame is not None
        assert frame.shape[:2] == (540, 960)
    finally:
        capture.release()
