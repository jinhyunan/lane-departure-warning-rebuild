from __future__ import annotations

from pathlib import Path

from ldw_modern.source_registry import (
    dataset_counts,
    load_sources,
    primary_case_counts,
    validate_case_matrix,
    validate_dataset_quotas,
    validate_source_schema,
)


MODERN_ROOT = Path(__file__).resolve().parents[1]


def test_sources_csv_matches_required_schema_and_20_sample_matrix() -> None:
    path = MODERN_ROOT / "data" / "sources.csv"

    validate_source_schema(path)
    records = load_sources(path)

    assert len(records) == 20
    assert dataset_counts(records) == {"CULane": 8, "BDD100K": 6, "TuSimple": 5, "Udacity": 1}
    assert primary_case_counts(records) == {
        "clear_baseline": 2,
        "straight_highway": 2,
        "curve": 2,
        "shadow": 2,
        "night_or_low_light": 2,
        "dazzle_or_glare": 2,
        "weak_or_no_line": 2,
        "road_edge_distractor": 2,
        "urban_complex": 2,
        "legacy_anchor": 2,
    }
    assert all(record.publish_policy == "no-raw-video" for record in records)
    validate_dataset_quotas(records)
    validate_case_matrix(records)


def test_source_paths_are_repo_relative() -> None:
    records = load_sources(MODERN_ROOT / "data" / "sources.csv")

    assert all(not record.local_path.is_absolute() for record in records)
    assert all(not record.profile_path.is_absolute() for record in records)
    assert all(str(record.local_path).startswith("data/samples/") for record in records)
    assert all(str(record.profile_path).startswith("data/profiles/") for record in records)
