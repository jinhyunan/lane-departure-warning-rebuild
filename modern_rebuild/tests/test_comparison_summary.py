from __future__ import annotations

import csv
import subprocess
import sys
from pathlib import Path

from ldw_modern.comparison_summary import (
    markdown_table,
    summarize_metrics_dir,
    summarize_metrics_file,
)


def test_summarize_metrics_file_computes_portfolio_rates(tmp_path: Path) -> None:
    metrics_path = tmp_path / "comparison_syn_case.csv"
    _write_metrics(
        metrics_path,
        [
            {
                "legacy_warning": "1",
                "first_modern_left_source": "detected",
                "first_modern_right_source": "detected",
                "first_modern_fallback": "0",
                "improved_warning_state": "normal",
                "improved_confidence": "0.80",
                "ml_used": "1",
                "ml_accepted": "1",
                "ml_confidence": "0.70",
            },
            {
                "legacy_warning": "0",
                "first_modern_left_source": "estimated",
                "first_modern_right_source": "detected",
                "first_modern_fallback": "1",
                "improved_warning_state": "caution",
                "improved_confidence": "0.60",
                "ml_used": "1",
                "ml_accepted": "0",
                "ml_confidence": "0.30",
            },
        ],
    )

    summary = summarize_metrics_file(metrics_path)

    assert summary.sample_id == "syn_case"
    assert summary.total_frames == 2
    assert summary.first_both_detect_rate == 0.5
    assert summary.first_fallback_rate == 0.5
    assert summary.improved_avg_confidence == 0.7
    assert summary.ml_used_rate == 1.0
    assert summary.ml_accepted_rate == 0.5
    assert summary.ml_avg_confidence == 0.5
    assert summary.legacy_warning_count == 1
    assert summary.improved_warning_states == ("caution", "normal")


def test_summarize_metrics_dir_and_markdown_table_are_sorted(tmp_path: Path) -> None:
    _write_metrics(
        tmp_path / "comparison_syn_b.csv",
        [
            {
                "legacy_warning": "0",
                "first_modern_left_source": "detected",
                "first_modern_right_source": "detected",
                "first_modern_fallback": "0",
                "improved_warning_state": "normal",
                "improved_confidence": "1.00",
                "ml_used": "1",
                "ml_accepted": "1",
                "ml_confidence": "0.80",
            }
        ],
    )
    _write_metrics(
        tmp_path / "comparison_syn_a.csv",
        [
            {
                "legacy_warning": "1",
                "first_modern_left_source": "missing",
                "first_modern_right_source": "detected",
                "first_modern_fallback": "0",
                "improved_warning_state": "unknown",
                "improved_confidence": "0.30",
                "ml_used": "0",
                "ml_accepted": "0",
                "ml_confidence": "0.00",
            }
        ],
    )

    summaries = summarize_metrics_dir(tmp_path)
    table = markdown_table(summaries)

    assert [summary.sample_id for summary in summaries] == ["syn_a", "syn_b"]
    assert "| syn_a | 1 | 0.000 | 0.000 | 0.300 | 0.000 | 0.000 | 0.000 | 1 | unknown |" in table
    assert "| syn_b | 1 | 1.000 | 0.000 | 1.000 | 1.000 | 1.000 | 0.800 | 0 | normal |" in table


def test_summarize_comparison_metrics_cli_writes_markdown(tmp_path: Path) -> None:
    metrics_dir = tmp_path / "metrics"
    metrics_dir.mkdir()
    output_path = tmp_path / "summary.md"
    _write_metrics(
        metrics_dir / "comparison_syn_cli.csv",
        [
            {
                "legacy_warning": "1",
                "first_modern_left_source": "detected",
                "first_modern_right_source": "detected",
                "first_modern_fallback": "0",
                "improved_warning_state": "normal",
                "improved_confidence": "0.90",
                "ml_used": "1",
                "ml_accepted": "1",
                "ml_confidence": "0.75",
            }
        ],
    )

    subprocess.run(
        [
            sys.executable,
            "scripts/summarize_comparison_metrics.py",
            "--metrics-dir",
            str(metrics_dir),
            "--out",
            str(output_path),
        ],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )

    text = output_path.read_text(encoding="utf-8")
    assert "# Modern Comparison Metrics Snapshot" in text
    assert "| syn_cli | 1 | 1.000 | 0.000 | 0.900 | 1.000 | 1.000 | 0.750 | 1 | normal |" in text


def _write_metrics(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = [
        "frame_index",
        "legacy_warning",
        "first_modern_left_source",
        "first_modern_right_source",
        "first_modern_fallback",
        "improved_left_source",
        "improved_right_source",
        "improved_fallback",
        "improved_warning_state",
        "improved_confidence",
        "ml_used",
        "ml_accepted",
        "ml_confidence",
        "improved_risk_score",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index, row in enumerate(rows):
            complete = {field: "" for field in fieldnames}
            complete["frame_index"] = str(index)
            complete.update(row)
            writer.writerow(complete)
