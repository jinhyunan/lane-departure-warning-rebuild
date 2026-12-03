#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


MODERN_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = MODERN_ROOT.parent
for src_path in (MODERN_ROOT / "src", REPO_ROOT / "legacy_rebuild" / "src"):
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

from ldw_modern.comparison_video import run_comparison_video  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate a four-panel LDW comparison video.")
    parser.add_argument("--input", required=True, help="Input video path.")
    parser.add_argument("--profile", required=True, help="Sample profile JSON path.")
    parser.add_argument("--out", required=True, help="Output MP4 path.")
    parser.add_argument("--metrics", help="Optional metrics CSV path.")
    parser.add_argument("--max-frames", type=int, help="Optional maximum number of frames.")
    parser.add_argument("--ml-model", help="Affine JSON or row CNN .pt checkpoint.")
    args = parser.parse_args(argv)

    run_comparison_video(
        Path(args.input),
        Path(args.profile),
        Path(args.out),
        max_frames=args.max_frames,
        metrics_path=Path(args.metrics) if args.metrics else None,
        ml_model_path=Path(args.ml_model) if args.ml_model else None,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
