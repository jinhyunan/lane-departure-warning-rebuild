# Modern Foundation Phase A Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build the modern benchmark foundation so detector work has a measurable data/profile/evaluation contract before tuning starts.

**Architecture:** `modern_rebuild` becomes a standalone Python package named `ldw_modern`. CSV remains the source-of-truth benchmark design registry, JSON profiles hold input assumptions and golden labels, and SQLite stores observed acquisition/evaluation evidence.

**Tech Stack:** Python standard library for foundation code, pytest and ruff for verification.

---

## Task 1: Project Package And Raw-Data Guard

**Files:**
- Create: `modern_rebuild/pyproject.toml`
- Modify: `.gitignore`
- Test: `modern_rebuild/tests/test_gitignore_policy.py`

- [ ] **Step 1: Write failing test**

```python
from pathlib import Path
import subprocess


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_raw_video_and_bulk_outputs_are_ignored_by_git() -> None:
    paths = [
        "modern_rebuild/data/samples/example.mp4",
        "modern_rebuild/outputs/example.sqlite",
        "modern_rebuild/outputs/evidence_frames/raw/example.jpg",
    ]
    completed = subprocess.run(
        ["git", "check-ignore", *paths],
        cwd=REPO_ROOT,
        check=True,
        text=True,
        capture_output=True,
    )
    ignored = set(completed.stdout.splitlines())
    assert ignored == set(paths)
```

- [ ] **Step 2: Run red test**

```bash
cd modern_rebuild
python -m pytest tests/test_gitignore_policy.py -q
```

Expected: FAIL because the raw-data ignore patterns are not complete.

- [ ] **Step 3: Implement**

Add package metadata and raw-data ignore rules.

- [ ] **Step 4: Run green test**

```bash
cd modern_rebuild
python -m pytest tests/test_gitignore_policy.py -q
```

Expected: PASS.

## Task 2: Source Registry

**Files:**
- Create: `modern_rebuild/src/ldw_modern/source_registry.py`
- Create: `modern_rebuild/data/sources.csv`
- Test: `modern_rebuild/tests/test_source_registry.py`

- [ ] **Step 1: Write failing tests**

```python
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
    assert all(record.publish_policy == "no-raw-video" for record in records)
    validate_dataset_quotas(records)
    validate_case_matrix(records)


def test_source_paths_are_repo_relative() -> None:
    records = load_sources(MODERN_ROOT / "data" / "sources.csv")
    assert all(str(record.local_path).startswith("data/samples/") for record in records)
    assert all(str(record.profile_path).startswith("data/profiles/") for record in records)
```

- [ ] **Step 2: Run red test**

```bash
cd modern_rebuild
python -m pytest tests/test_source_registry.py -q
```

Expected: FAIL because `ldw_modern.source_registry` and `data/sources.csv` do not exist yet.

- [ ] **Step 3: Implement**

Create `SourceRecord`, CSV parsing, schema validation, dataset quota validation, and case matrix validation.

- [ ] **Step 4: Run green test**

```bash
cd modern_rebuild
python -m pytest tests/test_source_registry.py -q
```

Expected: PASS.

## Task 3: Profile And Golden Schemas

**Files:**
- Create: `modern_rebuild/src/ldw_modern/profile_schema.py`
- Create: `modern_rebuild/src/ldw_modern/golden_schema.py`
- Create: `modern_rebuild/data/profiles/udacity_solidWhiteRight.json`
- Test: `modern_rebuild/tests/test_profile_schema.py`
- Test: `modern_rebuild/tests/test_golden_schema.py`

- [ ] **Step 1: Write failing tests**

```python
from pathlib import Path

from ldw_modern.golden_schema import classify_lane_fit, generate_hybrid_frame_indices, tolerance_px
from ldw_modern.profile_schema import load_profile


MODERN_ROOT = Path(__file__).resolve().parents[1]


def test_udacity_profile_loads_roi_and_golden_labels() -> None:
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")
    assert profile.sample_id == "udacity_solidWhiteRight"
    assert profile.roi_policy.type == "trapezoid"
    assert profile.golden_evaluation.y_anchors_normalized == {"bottom": 0.92, "mid": 0.76, "top": 0.60}
    assert len(profile.golden_frames) == 10
```

```python
def test_golden_tolerance_and_pass_levels() -> None:
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")
    config = profile.golden_evaluation
    assert tolerance_px(960, config.tolerance, "bottom") == 28.8
    golden = profile.golden_frames[0].right_lane
    assert classify_lane_fit(golden, golden, 960, config) == "strict_pass"
    top_relaxed = golden.with_updates(top_x=golden.top_x + 40)
    assert classify_lane_fit(top_relaxed, golden, 960, config) == "usable_pass"
    bottom_fail = golden.with_updates(bottom_x=golden.bottom_x + 80)
    assert classify_lane_fit(bottom_fail, golden, 960, config) == "fail"


def test_hybrid_sampling_is_deterministic_and_counts_uniform_and_case_frames() -> None:
    profile = load_profile(MODERN_ROOT / "data" / "profiles" / "udacity_solidWhiteRight.json")
    samples = generate_hybrid_frame_indices(profile.usable_clip, profile.case_interval, 5, 5)
    assert [sample.sampling_type for sample in samples].count("uniform") == 5
    assert [sample.sampling_type for sample in samples].count("case_focused") == 5
    assert samples == generate_hybrid_frame_indices(profile.usable_clip, profile.case_interval, 5, 5)
```

- [ ] **Step 2: Run red tests**

```bash
cd modern_rebuild
python -m pytest tests/test_profile_schema.py tests/test_golden_schema.py -q
```

Expected: FAIL because schema modules and profile JSON are not implemented.

- [ ] **Step 3: Implement**

Add typed dataclasses, JSON loading, required-field validation, tolerance clamping, pass-level classification, and deterministic hybrid sampling.

- [ ] **Step 4: Run green tests**

```bash
cd modern_rebuild
python -m pytest tests/test_profile_schema.py tests/test_golden_schema.py -q
```

Expected: PASS.

## Task 4: SQLite Evidence Schema And Prepare CLI

**Files:**
- Create: `modern_rebuild/src/ldw_modern/sample_status.py`
- Create: `modern_rebuild/src/ldw_modern/evaluation_schema.py`
- Create: `modern_rebuild/src/ldw_modern/prepare_samples.py`
- Create: `modern_rebuild/scripts/prepare_samples.py`
- Test: `modern_rebuild/tests/test_evaluation_schema.py`
- Test: `modern_rebuild/tests/test_prepare_samples.py`

- [ ] **Step 1: Write failing tests**

```python
import sqlite3

from ldw_modern.evaluation_schema import initialize_schema, table_names


def test_evaluation_schema_creates_required_tables() -> None:
    conn = sqlite3.connect(":memory:")
    initialize_schema(conn)
    assert table_names(conn) >= {
        "schema_meta",
        "sample_status_runs",
        "samples",
        "profiles",
        "golden_frames",
        "frame_predictions",
        "lane_states",
        "decisions",
        "evaluation_summary",
    }
```

```python
import sqlite3
from pathlib import Path

from ldw_modern.prepare_samples import main


MODERN_ROOT = Path(__file__).resolve().parents[1]


def test_prepare_samples_check_writes_status_rows(tmp_path) -> None:
    db_path = tmp_path / "status.sqlite"
    exit_code = main([
        "check",
        "--sources",
        str(MODERN_ROOT / "data" / "sources.csv"),
        "--db",
        str(db_path),
    ])
    assert exit_code == 0
    conn = sqlite3.connect(db_path)
    rows = conn.execute("select observed_status, count(*) from sample_status_runs group by observed_status").fetchall()
    counts = dict(rows)
    assert sum(counts.values()) == 20
    assert set(counts) <= {"needs_manual_download", "present"}
```

- [ ] **Step 2: Run red tests**

```bash
cd modern_rebuild
python -m pytest tests/test_evaluation_schema.py tests/test_prepare_samples.py -q
```

Expected: FAIL because schema and CLI do not exist.

- [ ] **Step 3: Implement**

Add SQLite schema DDL, sample status run dataclass, source status checks, CLI argument parsing, and script wrapper.

- [ ] **Step 4: Run green tests**

```bash
cd modern_rebuild
python -m pytest tests/test_evaluation_schema.py tests/test_prepare_samples.py -q
```

Expected: PASS.

## Task 5: Verification And Commit

- [ ] Run all modern tests:

```bash
cd modern_rebuild
python -m pytest -q
```

- [ ] Run ruff:

```bash
cd modern_rebuild
ruff check .
```

- [ ] Run CLI:

```bash
cd modern_rebuild
python scripts/prepare_samples.py check --sources data/sources.csv --db outputs/sample_status.sqlite
```

- [ ] Run raw-data guard:

```bash
git check-ignore modern_rebuild/data/samples/example.mp4
git check-ignore modern_rebuild/outputs/example.sqlite
git check-ignore modern_rebuild/outputs/evidence_frames/raw/example.jpg
```

- [ ] Commit:

```bash
git add .gitignore docs/superpowers/plans modern_rebuild
git commit -m "feat: add modern benchmark foundation"
```
