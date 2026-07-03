from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ComparisonMetricSummary:
    sample_id: str
    total_frames: int
    first_both_detect_rate: float
    first_fallback_rate: float
    improved_avg_confidence: float
    ml_used_rate: float
    ml_accepted_rate: float
    ml_avg_confidence: float
    legacy_warning_count: int
    improved_warning_states: tuple[str, ...]


def summarize_metrics_file(path: Path) -> ComparisonMetricSummary:
    with Path(path).open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    total = len(rows)
    if total == 0:
        raise ValueError(f"metrics file has no rows: {path}")
    return ComparisonMetricSummary(
        sample_id=_sample_id_from_path(Path(path)),
        total_frames=total,
        first_both_detect_rate=_rate(
            row["first_modern_left_source"] == "detected"
            and row["first_modern_right_source"] == "detected"
            for row in rows
        ),
        first_fallback_rate=_rate(row["first_modern_fallback"] == "1" for row in rows),
        improved_avg_confidence=_mean(float(row["improved_confidence"]) for row in rows),
        ml_used_rate=_rate(_row_truthy(row, "ml_used") for row in rows),
        ml_accepted_rate=_rate(_row_truthy(row, "ml_accepted") for row in rows),
        ml_avg_confidence=_mean(float(row.get("ml_confidence", "0") or 0.0) for row in rows),
        legacy_warning_count=sum(row["legacy_warning"] == "1" for row in rows),
        improved_warning_states=tuple(sorted({row["improved_warning_state"] for row in rows})),
    )


def summarize_metrics_dir(path: Path) -> list[ComparisonMetricSummary]:
    return [
        summarize_metrics_file(metrics_path)
        for metrics_path in sorted(Path(path).glob("comparison_syn_*.csv"))
    ]


def markdown_table(summaries: list[ComparisonMetricSummary]) -> str:
    lines = [
        "| Sample | Frames | First Modern Both Detected | First Modern Fallback | Improved Avg Confidence | ML Used | ML Accepted | ML Avg Confidence | Legacy Warning Frames | Improved States |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for summary in summaries:
        lines.append(
            "| "
            + " | ".join(
                [
                    summary.sample_id,
                    str(summary.total_frames),
                    f"{summary.first_both_detect_rate:.3f}",
                    f"{summary.first_fallback_rate:.3f}",
                    f"{summary.improved_avg_confidence:.3f}",
                    f"{summary.ml_used_rate:.3f}",
                    f"{summary.ml_accepted_rate:.3f}",
                    f"{summary.ml_avg_confidence:.3f}",
                    str(summary.legacy_warning_count),
                    ", ".join(summary.improved_warning_states),
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def _sample_id_from_path(path: Path) -> str:
    stem = path.stem
    prefix = "comparison_"
    return stem[len(prefix) :] if stem.startswith(prefix) else stem


def _rate(values) -> float:
    items = list(values)
    if not items:
        return 0.0
    return sum(items) / len(items)


def _mean(values) -> float:
    items = list(values)
    if not items:
        return 0.0
    return sum(items) / len(items)


def _row_truthy(row: dict[str, str], key: str) -> bool:
    return row.get(key, "0") == "1"
