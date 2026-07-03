from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

import cv2

from ldw_modern.comparison_video import run_comparison_video
from ldw_modern.synthetic_benchmark import (
    GenerationConfig,
    SYNTHETIC_SPECS,
    write_synthetic_sample,
)


def test_run_comparison_video_writes_four_column_video_and_metrics(tmp_path: Path) -> None:
    samples_dir = tmp_path / "samples"
    profiles_dir = tmp_path / "profiles"
    profile_path = write_synthetic_sample(
        SYNTHETIC_SPECS[0],
        samples_dir=samples_dir,
        profiles_dir=profiles_dir,
        config=GenerationConfig(frame_count=12, fps=6.0),
    )
    input_path = samples_dir / "syn_clear_01.mp4"
    output_path = tmp_path / "comparison.mp4"
    metrics_path = tmp_path / "comparison.csv"

    summary = run_comparison_video(
        input_path,
        profile_path,
        output_path,
        max_frames=3,
        metrics_path=metrics_path,
    )

    assert summary.frames_processed == 3
    assert summary.output_path == output_path
    assert summary.metrics_path == metrics_path
    _assert_video_shape(output_path, width=960 * 4, height=540, frame_count=3)

    with metrics_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 3
    assert set(rows[0]) >= {
        "frame_index",
        "legacy_warning",
        "first_modern_left_source",
        "first_modern_right_source",
        "improved_detector",
        "ml_used",
        "ml_accepted",
        "ml_confidence",
        "improved_warning_state",
        "improved_confidence",
    }


def test_generate_comparison_video_cli_smoke(tmp_path: Path) -> None:
    samples_dir = tmp_path / "samples"
    profiles_dir = tmp_path / "profiles"
    profile_path = write_synthetic_sample(
        SYNTHETIC_SPECS[1],
        samples_dir=samples_dir,
        profiles_dir=profiles_dir,
        config=GenerationConfig(frame_count=12, fps=6.0),
    )
    input_path = samples_dir / "syn_clear_02.mp4"
    output_path = tmp_path / "cli_comparison.mp4"
    metrics_path = tmp_path / "cli_comparison.csv"

    subprocess.run(
        [
            sys.executable,
            "scripts/generate_comparison_video.py",
            "--input",
            str(input_path),
            "--profile",
            str(profile_path),
            "--out",
            str(output_path),
            "--metrics",
            str(metrics_path),
            "--max-frames",
            "2",
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )

    _assert_video_shape(output_path, width=960 * 4, height=540, frame_count=2)
    with metrics_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2


def _assert_video_shape(path: Path, *, width: int, height: int, frame_count: int) -> None:
    capture = cv2.VideoCapture(str(path))
    try:
        assert capture.isOpened()
        assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == width
        assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) == height
        assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == frame_count
        ok, frame = capture.read()
        assert ok
        assert frame is not None
        assert frame.shape[:2] == (height, width)
    finally:
        capture.release()
