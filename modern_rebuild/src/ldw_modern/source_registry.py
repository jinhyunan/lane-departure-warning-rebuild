from __future__ import annotations

import csv
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


REQUIRED_COLUMNS = (
    "sample_id",
    "dataset",
    "primary_case",
    "secondary_cases",
    "source_url",
    "license",
    "download_mode",
    "local_path",
    "profile_path",
    "publish_policy",
    "target_status",
    "notes",
)

EXPECTED_DATASET_COUNTS = {"CULane": 8, "BDD100K": 6, "TuSimple": 5, "Udacity": 1}

EXPECTED_CASE_DATASETS = {
    "clear_baseline": {"TuSimple": 2},
    "straight_highway": {"TuSimple": 2},
    "curve": {"CULane": 1, "BDD100K": 1},
    "shadow": {"CULane": 1, "BDD100K": 1},
    "night_or_low_light": {"CULane": 1, "BDD100K": 1},
    "dazzle_or_glare": {"CULane": 1, "BDD100K": 1},
    "weak_or_no_line": {"CULane": 2},
    "road_edge_distractor": {"CULane": 1, "BDD100K": 1},
    "urban_complex": {"BDD100K": 1, "CULane": 1},
    "legacy_anchor": {"Udacity": 1, "TuSimple": 1},
}


@dataclass(frozen=True)
class SourceRecord:
    sample_id: str
    dataset: str
    primary_case: str
    secondary_cases: tuple[str, ...]
    source_url: str
    license: str
    download_mode: str
    local_path: Path
    profile_path: Path
    publish_policy: str
    target_status: str
    notes: str


def validate_source_schema(path: Path) -> None:
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError(f"{path} has no CSV header")
        missing = [column for column in REQUIRED_COLUMNS if column not in reader.fieldnames]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")


def load_sources(path: Path) -> list[SourceRecord]:
    validate_source_schema(path)
    records: list[SourceRecord] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            records.append(_record_from_row(row))
    return records


def dataset_counts(records: list[SourceRecord]) -> dict[str, int]:
    return dict(Counter(record.dataset for record in records))


def primary_case_counts(records: list[SourceRecord]) -> dict[str, int]:
    return dict(Counter(record.primary_case for record in records))


def validate_dataset_quotas(records: list[SourceRecord]) -> None:
    observed = dataset_counts(records)
    if observed != EXPECTED_DATASET_COUNTS:
        raise ValueError(f"dataset quota mismatch: expected {EXPECTED_DATASET_COUNTS}, got {observed}")


def validate_case_matrix(records: list[SourceRecord]) -> None:
    observed: dict[str, Counter[str]] = {}
    for record in records:
        observed.setdefault(record.primary_case, Counter())
        observed[record.primary_case][record.dataset] += 1

    expected_cases = set(EXPECTED_CASE_DATASETS)
    observed_cases = set(observed)
    if observed_cases != expected_cases:
        raise ValueError(f"case set mismatch: expected {expected_cases}, got {observed_cases}")

    for case_name, expected_datasets in EXPECTED_CASE_DATASETS.items():
        case_observed = dict(observed[case_name])
        if case_observed != expected_datasets:
            raise ValueError(
                f"case matrix mismatch for {case_name}: "
                f"expected {expected_datasets}, got {case_observed}"
            )


def _record_from_row(row: dict[str, str]) -> SourceRecord:
    return SourceRecord(
        sample_id=row["sample_id"].strip(),
        dataset=row["dataset"].strip(),
        primary_case=row["primary_case"].strip(),
        secondary_cases=_split_secondary_cases(row["secondary_cases"]),
        source_url=row["source_url"].strip(),
        license=row["license"].strip(),
        download_mode=row["download_mode"].strip(),
        local_path=Path(row["local_path"].strip()),
        profile_path=Path(row["profile_path"].strip()),
        publish_policy=row["publish_policy"].strip(),
        target_status=row["target_status"].strip(),
        notes=row["notes"].strip(),
    )


def _split_secondary_cases(value: str) -> tuple[str, ...]:
    text = value.strip()
    if not text:
        return ()
    return tuple(part.strip() for part in text.split("|") if part.strip())
