#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path


MODERN_ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = MODERN_ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))

from ldw_modern.comparison_summary import markdown_table, summarize_metrics_dir  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Summarize comparison-video metrics.")
    parser.add_argument("--metrics-dir", default="outputs")
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)

    summaries = summarize_metrics_dir(Path(args.metrics_dir))
    if not summaries:
        raise SystemExit(f"no comparison_syn_*.csv files found in {args.metrics_dir}")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(_document(summaries), encoding="utf-8")
    return 0


def _document(summaries) -> str:
    return (
        "# Modern Comparison Metrics Snapshot\n\n"
        "Generated from local `outputs/comparison_syn_*.csv` files. "
        "Videos and CSV metrics are ignored local evidence artifacts; this table is the "
        "tracked portfolio summary.\n\n"
        + markdown_table(summaries)
        + "\n"
    )


if __name__ == "__main__":
    raise SystemExit(main())
