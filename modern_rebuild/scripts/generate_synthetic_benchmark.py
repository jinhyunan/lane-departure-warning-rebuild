#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


MODERN_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = MODERN_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from ldw_modern.synthetic_benchmark import GenerationConfig, write_synthetic_benchmark  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate deterministic synthetic LDW benchmark.")
    parser.add_argument("--samples-dir", default="data/samples")
    parser.add_argument("--profiles-dir", default="data/profiles")
    parser.add_argument("--manifest", default="data/synthetic_sources.csv")
    parser.add_argument("--frame-count", type=int, default=240)
    parser.add_argument("--fps", type=float, default=30.0)
    args = parser.parse_args(argv)

    write_synthetic_benchmark(
        samples_dir=Path(args.samples_dir),
        profiles_dir=Path(args.profiles_dir),
        manifest_path=Path(args.manifest),
        config=GenerationConfig(frame_count=args.frame_count, fps=args.fps),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
