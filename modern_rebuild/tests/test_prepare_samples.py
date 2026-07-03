from __future__ import annotations

import sqlite3
from pathlib import Path

from ldw_modern.prepare_samples import main


MODERN_ROOT = Path(__file__).resolve().parents[1]


def test_prepare_samples_check_writes_status_rows(tmp_path: Path) -> None:
    db_path = tmp_path / "status.sqlite"

    exit_code = main(
        [
            "check",
            "--sources",
            str(MODERN_ROOT / "data" / "sources.csv"),
            "--db",
            str(db_path),
        ]
    )

    assert exit_code == 0
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "select observed_status, count(*) from sample_status_runs group by observed_status"
    ).fetchall()
    counts = dict(rows)
    assert sum(counts.values()) == 20
    assert set(counts) <= {"needs_manual_download", "present"}
