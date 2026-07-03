from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from ldw_modern.ml_adapter import prediction_to_detection
from ldw_modern.ml_lane_regressor import (
    LearnedLaneRegressor,
    collect_training_samples,
    load_regressor,
    save_regressor,
    train_regressor,
)
from ldw_modern.profile_schema import LaneAnchors, load_profile
from ldw_modern.synthetic_benchmark import GenerationConfig, SYNTHETIC_SPECS, write_synthetic_sample


def test_train_regressor_predicts_lane_points_from_synthetic_frames(tmp_path: Path) -> None:
    samples_dir = tmp_path / "samples"
    profiles_dir = tmp_path / "profiles"
    profile_path = write_synthetic_sample(
        SYNTHETIC_SPECS[0],
        samples_dir=samples_dir,
        profiles_dir=profiles_dir,
        config=GenerationConfig(frame_count=30, fps=10.0),
    )
    profile = load_profile(profile_path)
    training_samples = collect_training_samples(
        video_path=samples_dir / "syn_clear_01.mp4",
        profile=profile,
    )

    model = train_regressor(training_samples)
    prediction = model.predict_frame(
        video_path=samples_dir / "syn_clear_01.mp4",
        profile=profile,
        frame_index=0,
    )

    assert prediction.left is not None
    assert prediction.right is not None
    result = prediction_to_detection(prediction, profile)
    assert result.left_lane.anchors is not None
    assert result.right_lane.anchors is not None
    _assert_anchors_close(result.left_lane.anchors, profile.golden_frames[0].left_lane, abs_px=18)
    _assert_anchors_close(result.right_lane.anchors, profile.golden_frames[0].right_lane, abs_px=18)


def test_regressor_round_trips_through_json(tmp_path: Path) -> None:
    model = LearnedLaneRegressor(
        left_coefficients=((1.0, 0.0), (1.0, 0.0), (1.0, 0.0)),
        right_coefficients=((1.0, 0.0), (1.0, 0.0), (1.0, 0.0)),
        min_confidence=0.20,
    )
    path = tmp_path / "model.json"

    save_regressor(model, path)
    loaded = load_regressor(path)

    assert loaded == model


def test_collect_training_samples_skips_hidden_lane_tags(tmp_path: Path) -> None:
    samples_dir = tmp_path / "samples"
    profiles_dir = tmp_path / "profiles"
    profile_path = write_synthetic_sample(
        SYNTHETIC_SPECS[13],
        samples_dir=samples_dir,
        profiles_dir=profiles_dir,
        config=GenerationConfig(frame_count=30, fps=10.0),
    )
    profile = load_profile(profile_path)

    samples = collect_training_samples(
        video_path=samples_dir / "syn_weak_02.mp4",
        profile=profile,
    )

    assert samples
    assert all("right_lane_not_rendered" not in sample.scene_tags for sample in samples)


def test_train_ml_lane_regressor_cli_writes_model(tmp_path: Path) -> None:
    samples_dir = tmp_path / "samples"
    profiles_dir = tmp_path / "profiles"
    for spec in (SYNTHETIC_SPECS[0], SYNTHETIC_SPECS[1]):
        write_synthetic_sample(
            spec,
            samples_dir=samples_dir,
            profiles_dir=profiles_dir,
            config=GenerationConfig(frame_count=30, fps=10.0),
        )
    model_path = tmp_path / "ml_lane_regressor.json"

    subprocess.run(
        [
            sys.executable,
            "scripts/train_ml_lane_regressor.py",
            "--samples-dir",
            str(samples_dir),
            "--profiles-dir",
            str(profiles_dir),
            "--out",
            str(model_path),
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )

    assert load_regressor(model_path).min_confidence == 0.20


def _assert_anchors_close(actual: LaneAnchors, expected: LaneAnchors, abs_px: float) -> None:
    assert actual.bottom_x == pytest.approx(expected.bottom_x, abs=abs_px)
    assert actual.mid_x == pytest.approx(expected.mid_x, abs=abs_px)
    assert actual.top_x == pytest.approx(expected.top_x, abs=abs_px)
