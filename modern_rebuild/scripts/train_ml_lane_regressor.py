#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


MODERN_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = MODERN_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from ldw_modern.ml_lane_regressor import (  # noqa: E402
    collect_training_samples,
    save_regressor,
    train_regressor,
)
from ldw_modern.profile_schema import load_profile  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train deterministic lightweight ML lane regressor.")
    parser.add_argument("--samples-dir", default="data/samples")
    parser.add_argument("--profiles-dir", default="data/profiles")
    parser.add_argument("--out", default="data/models/ml_lane_regressor.json")
    args = parser.parse_args(argv)

    samples_dir = Path(args.samples_dir)
    training_samples = []
    for profile_path in sorted(Path(args.profiles_dir).glob("syn_*.json")):
        profile = load_profile(profile_path)
        video_path = samples_dir / f"{profile.sample_id}.mp4"
        training_samples.extend(
            collect_training_samples(
                video_path=video_path,
                profile=profile,
            )
        )
    model = train_regressor(training_samples)
    save_regressor(model, Path(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
