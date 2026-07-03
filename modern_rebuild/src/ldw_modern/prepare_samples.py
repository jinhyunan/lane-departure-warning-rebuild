from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from ldw_modern.evaluation_schema import connect, initialize_schema, insert_sample_status_run
from ldw_modern.sample_status import SampleStatusRun
from ldw_modern.source_registry import SourceRecord, load_sources


def check_sources(records: list[SourceRecord], modern_root: Path) -> list[SampleStatusRun]:
    runs: list[SampleStatusRun] = []
    for record in records:
        local_path = modern_root / record.local_path
        exists = local_path.exists()
        runs.append(
            SampleStatusRun(
                sample_id=record.sample_id,
                observed_status="present" if exists else "needs_manual_download",
                local_file_exists=exists,
            )
        )
    return runs


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "check":
        sources_path = Path(args.sources)
        modern_root = sources_path.resolve().parents[1]
        records = load_sources(sources_path)
        runs = check_sources(records, modern_root)

        conn = connect(Path(args.db))
        initialize_schema(conn)
        for run in runs:
            insert_sample_status_run(conn, run)

        counts: dict[str, int] = {}
        for run in runs:
            counts[run.observed_status] = counts.get(run.observed_status, 0) + 1
        print(_format_counts(counts))
        return 0

    parser.error(f"unsupported command: {args.command}")
    return 2


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare and validate modern LDW benchmark samples.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    check = subparsers.add_parser("check", help="Check registered source local-file status.")
    check.add_argument("--sources", required=True, help="Path to modern_rebuild/data/sources.csv")
    check.add_argument("--db", required=True, help="SQLite database path for status evidence")
    return parser


def _format_counts(counts: dict[str, int]) -> str:
    parts = [f"{status}={count}" for status, count in sorted(counts.items())]
    return "sample_status " + " ".join(parts)
