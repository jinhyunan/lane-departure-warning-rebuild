from __future__ import annotations

import subprocess
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_raw_video_and_bulk_outputs_are_ignored_by_git() -> None:
    paths = [
        "modern_rebuild/data/samples/example.mp4",
        "modern_rebuild/outputs/example.sqlite",
        "modern_rebuild/outputs/example.csv",
        "modern_rebuild/outputs/example.mp4",
        "modern_rebuild/outputs/evidence_frames/raw/example.jpg",
    ]

    completed = subprocess.run(
        ["git", "check-ignore", *paths],
        cwd=REPO_ROOT,
        check=True,
        text=True,
        capture_output=True,
    )

    assert set(completed.stdout.splitlines()) == set(paths)
