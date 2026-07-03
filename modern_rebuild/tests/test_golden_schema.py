from __future__ import annotations

from pathlib import Path

from ldw_modern.golden_schema import classify_lane_fit, generate_hybrid_frame_indices, tolerance_px
from ldw_modern.profile_schema import load_profile


MODERN_ROOT = Path(__file__).resolve().parents[1]


def test_golden_tolerance_and_pass_levels() -> None:
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")
    config = profile.golden_evaluation
    golden = profile.golden_frames[0].right_lane

    assert tolerance_px(960, config.tolerance, "bottom") == 28.8
    assert classify_lane_fit(golden, golden, 960, config) == "strict_pass"
    assert classify_lane_fit(golden.with_updates(top_x=golden.top_x + 40), golden, 960, config) == (
        "usable_pass"
    )
    assert classify_lane_fit(
        golden.with_updates(bottom_x=golden.bottom_x + 80),
        golden,
        960,
        config,
    ) == "fail"


def test_hybrid_sampling_is_deterministic_and_counts_uniform_and_case_frames() -> None:
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")

    samples = generate_hybrid_frame_indices(profile.usable_clip, profile.case_interval, 5, 5)

    assert [sample.sampling_type for sample in samples].count("uniform") == 5
    assert [sample.sampling_type for sample in samples].count("case_focused") == 5
    assert samples == generate_hybrid_frame_indices(profile.usable_clip, profile.case_interval, 5, 5)
