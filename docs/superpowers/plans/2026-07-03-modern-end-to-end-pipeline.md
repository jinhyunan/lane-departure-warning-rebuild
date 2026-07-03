# Modern End-to-End Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a portfolio-ready lane departure warning comparison pipeline: preserved legacy rebuild, first modern classical CV, improved modern classical/control pipeline, ML comparison, 20-video benchmark evidence, comparison videos, and presentation artifacts.

**Architecture:** Keep `legacy_rebuild/` immutable as the restoration baseline. Build `modern_rebuild/` as a separate Python package named `ldw_modern` with data registry, profile-bound golden labels, SQLite evidence, detector variants, evaluation metrics, and report/video exporters. Raw video stays out of git; source metadata, profiles, golden labels, reproducible scripts, and summary outputs are tracked.

**Tech Stack:** Python 3.11+, OpenCV, NumPy, SQLite, pytest, ruff, optional PyTorch/ONNX Runtime for the ML comparison phase.

---

## File Structure

Create or modify these files in the modern track:

```text
modern_rebuild/
  pyproject.toml
  README.md
  data/
    sources.csv
    profiles/*.json
  scripts/
    prepare_samples.py
    adapters/
      bdd100k.py
      culane.py
      tusimple.py
      udacity.py
  src/ldw_modern/
    __init__.py
    source_registry.py
    profile_schema.py
    golden_schema.py
    evaluation_schema.py
    sample_status.py
    prepare_samples.py
    adapters/
      __init__.py
      base.py
      bdd100k.py
      culane.py
      tusimple.py
      udacity.py
  tests/
    test_source_registry.py
    test_profile_schema.py
    test_golden_schema.py
    test_evaluation_schema.py
    test_prepare_samples.py
    test_gitignore_policy.py
```

Shared repo files:

```text
.gitignore
README.md
docs/portfolio/
docs/superpowers/specs/
docs/superpowers/plans/
```

## Execution Phases

### Phase A: Benchmark Foundation

Build the data contract before detector tuning. This phase must pass without raw videos so the project can be reviewed from git alone.

- [ ] Add `modern_rebuild/pyproject.toml` with `ldw-modern-prepare-samples` console script.
- [ ] Add source registry parsing and validation for the 20-video matrix.
- [ ] Add profile schema validation for ROI policy, expected geometry, golden sampling, intervals, and golden frames.
- [ ] Add golden geometry helpers for tolerance calculation, strict/usable/fail classification, and deterministic hybrid frame sampling.
- [ ] Add SQLite schema initialization for acquisition and evaluation evidence tables.
- [ ] Add `prepare_samples check` CLI that maps each source row into an acquisition lifecycle state.
- [ ] Add `.gitignore` rules preventing raw sample videos and bulky local evidence from being committed.
- [ ] Commit: `feat: add modern benchmark foundation`.

### Phase B: First Modern Classical CV

Implement the explainable segment-first detector.

- [ ] Add ROI extraction from profile-defined trapezoid points.
- [ ] Add preprocessing: grayscale, optional color mask, blur, Canny.
- [ ] Add `cv2.HoughLinesP` segment extraction.
- [ ] Add side classification, segment scoring, robust line fit, and lane source labels (`detected`, `estimated`, `missing`).
- [ ] Add synthetic tests for clear lanes, right road-edge distractor rejection, one-lane fallback, and golden anchor pass/fail.
- [ ] Add overlay exporter distinguishing detected lanes from estimated fallback lanes.
- [ ] Commit: `feat: add segment-first modern detector`.

### Phase C: Improved Modern Control And Evaluation

Turn frame-level detections into auditable state and warning decisions.

- [ ] Add detection KPIs: `golden_both_lane_detected_pass_rate`, `right_lane_pass_rate`, `distractor_rejection_rate`, `distractor_failure_count`, `wrong_high_confidence_count`.
- [ ] Add alpha-beta filters for lane center and heading proxy with the documented gains.
- [ ] Add confidence accumulator and warning states: `normal`, `caution`, `warning`, `unknown`.
- [ ] Write SQLite rows for frame predictions, lane states, decisions, and evaluation summaries.
- [ ] Commit: `feat: add modern control-state evaluation`.

### Phase D: 20-Video Benchmark

Populate the case-first benchmark without committing raw videos.

- [ ] Fill `modern_rebuild/data/sources.csv` with the 20 planned samples and source metadata.
- [ ] Add profile JSON files for acquired samples, each with usable interval, case interval, and 10 golden frames.
- [ ] Run `prepare_samples check` to capture acquisition status in SQLite.
- [ ] Run legacy, first modern, and improved modern pipelines on the available samples.
- [ ] Commit metadata, profiles, and small summaries only.

### Phase E: ML Comparison Baseline

Add ML as a measured comparison rather than replacing the classical modernization story.

- [ ] Select one practical lane detection or lane segmentation model with a documented source and reproducible local inference path.
- [ ] Wrap model output into the same lane-anchor contract used by the classical pipeline.
- [ ] Record ML metrics in the same SQLite schema and report tables.
- [ ] Commit: `feat: add ml lane baseline comparison`.

### Phase F: Portfolio Presentation And Video Evidence

Package the project for review.

- [ ] Generate comparison videos showing original frame, legacy restoration, first modern, improved modern, and ML output where available.
- [ ] Generate a presentation under `docs/portfolio/` explaining the story: restoration, explicit ROI/profile assumptions, segment-first detection, control-state evaluation, ML comparison, and benchmark limitations.
- [ ] Update root `README.md` and `modern_rebuild/README.md` with setup, data policy, metrics, and known limitations.
- [ ] Commit: `docs: add portfolio comparison presentation`.

## Phase A Test Plan

Run these commands from `modern_rebuild/` during Phase A:

```bash
python -m pytest -q
ruff check .
python scripts/prepare_samples.py check --sources data/sources.csv --db outputs/sample_status.sqlite
git check-ignore modern_rebuild/data/samples/example.mp4
git check-ignore modern_rebuild/outputs/example.sqlite
git check-ignore modern_rebuild/outputs/evidence_frames/raw/example.jpg
```

Expected result:

```text
all tests pass
ruff reports no issues
prepare_samples exits 0 and reports 20 registered samples as needs_manual_download or present
git check-ignore reports all raw-data paths as ignored
```

## Quality Gates

- `legacy_rebuild/` remains unchanged unless the user explicitly asks to change the restoration.
- Raw videos are not committed.
- Fallback estimates never count as detected-lane success.
- Golden frames are profile-bound regression labels, not universal ground truth.
- Every phase has tests before production code and a commit after verification.
