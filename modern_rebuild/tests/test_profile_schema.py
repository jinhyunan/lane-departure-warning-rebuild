from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from ldw_modern.profile_schema import load_profile, validate_profile


MODERN_ROOT = Path(__file__).resolve().parents[1]


def test_udacity_profile_loads_roi_policy_intervals_and_golden_labels() -> None:
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")

    assert profile.sample_id == "udacity_solidWhiteRight"
    assert profile.profile_id == "udacity_solidWhiteRight_profile"
    assert profile.video_path == Path("data/samples/udacity_solidWhiteRight.mp4")
    assert profile.resolution.width == 960
    assert profile.resolution.height == 540
    assert profile.roi_policy.type == "trapezoid"
    assert profile.roi_policy.points_normalized["bottom_left"] == (0.08, 0.95)
    assert profile.golden_evaluation.y_anchors_normalized == {
        "bottom": 0.92,
        "mid": 0.76,
        "top": 0.60,
    }
    assert profile.usable_clip is not None
    assert profile.case_interval is not None
    assert profile.golden_sampling is not None
    assert profile.golden_sampling.uniform_count == 5
    assert profile.golden_sampling.case_focused_count == 5
    assert len(profile.golden_frames) == 10
    assert {frame.sampling_type for frame in profile.golden_frames} == {"uniform", "case_focused"}


def test_real_road_profiles_load_without_golden_labels() -> None:
    for filename, width, height in [
        ("udacity_solidYellowLeft.json", 960, 540),
        ("udacity_challenge.json", 1280, 720),
    ]:
        profile = load_profile(MODERN_ROOT / "data" / "profiles" / filename)

        assert profile.sample_id.startswith("udacity_")
        assert profile.resolution.width == width
        assert profile.resolution.height == height
        assert profile.usable_clip is not None
        assert profile.case_interval is not None
        assert profile.golden_sampling is None
        assert profile.golden_frames == ()


def test_profile_validation_rejects_out_of_range_roi_points() -> None:
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")
    invalid_roi = replace(
        profile.roi_policy,
        points_normalized={**profile.roi_policy.points_normalized, "top_left": (1.2, 0.58)},
    )

    with pytest.raises(ValueError, match="normalized ROI point"):
        validate_profile(replace(profile, roi_policy=invalid_roi))


def test_profile_validation_rejects_negative_resolution_and_bad_intervals() -> None:
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")

    with pytest.raises(ValueError, match="resolution"):
        validate_profile(replace(profile, resolution=replace(profile.resolution, width=0)))

    bad_interval = replace(profile.usable_clip, start_frame=200, end_frame=100)
    with pytest.raises(ValueError, match="interval"):
        validate_profile(replace(profile, usable_clip=bad_interval))


def test_profile_validation_rejects_duplicate_golden_frame_keys() -> None:
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")
    duplicated = (profile.golden_frames[0], profile.golden_frames[0], *profile.golden_frames[2:])

    with pytest.raises(ValueError, match="duplicate golden frame"):
        validate_profile(replace(profile, golden_frames=duplicated))
