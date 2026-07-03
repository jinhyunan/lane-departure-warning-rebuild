# Synthetic Benchmark Phase D Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a reproducible 20-video synthetic benchmark so the portfolio can generate case-by-case comparison outputs without committing raw third-party datasets.

**Architecture:** Keep `data/sources.csv` as the public-dataset benchmark registry. Add a separate generated benchmark manifest under `modern_rebuild/data/synthetic_sources.csv`, tracked synthetic profiles under `modern_rebuild/data/profiles/syn_*.json`, and ignored generated videos under `modern_rebuild/data/samples/syn_*.mp4`. Add scripts that generate those videos and profiles deterministically.

**Tech Stack:** Python, NumPy, OpenCV headless, existing profile/golden schemas.

---

## Task 1: Synthetic Benchmark Registry

- [x] Add `modern_rebuild/src/ldw_modern/synthetic_benchmark.py` with 20 `SyntheticSampleSpec` rows.
- [x] Add `modern_rebuild/scripts/generate_synthetic_benchmark.py`.
- [x] Add tests proving the synthetic matrix has 20 samples, 10 cases x 2 videos, and deterministic sample IDs.

## Task 2: Video/Profile Generation

- [x] Generate deterministic 960x540 MP4 clips into `modern_rebuild/data/samples/`; default benchmark clips use 240 frames at 30 FPS.
- [x] Generate one profile JSON per clip with ROI, expected geometry, usable interval, case interval, hybrid sampling, and 10 golden frames.
- [x] Add tests that generation writes one video and profile into a temporary directory and that the profile loads through `load_profile`.
- [x] Lock the default golden protocol to uniform frames `0,60,120,179,239` and case-focused frames `60,90,120,150,180`.

## Task 3: Comparison Pipeline Scaffold

- [ ] Add a comparison script that can read a profile and video, run legacy restoration, first modern detector, and improved modern control/evaluation.
- [ ] Generate comparison videos from synthetic input.
- [ ] Keep generated MP4 outputs local/ignored unless intentionally small and explicitly staged later.

Note: comparison-video implementation is the next slice after this synthetic benchmark commit. The
current Phase D commit establishes the deterministic input set that the comparison pipeline will
consume.

## Task 4: README And Verification

- [ ] Document the distinction between public benchmark registry and generated synthetic benchmark.
- [ ] Run:

```bash
cd modern_rebuild
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/python scripts/generate_synthetic_benchmark.py --samples-dir data/samples --profiles-dir data/profiles --manifest data/synthetic_sources.csv
```

- [ ] Commit tracked code, tests, profiles, manifest, and docs; do not commit generated MP4 files.
