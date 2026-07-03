# Modern Control Evaluation Phase C Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the improved modern layer: golden geometry KPIs, alpha-beta lane-state estimation, confidence accumulation, risk-scored warning states, and SQLite evidence helpers.

**Architecture:** Keep `segment_detector.py` as the measurement producer. Add `control_state.py` for alpha-beta and warning decisions, and `evaluation_metrics.py` for golden/KPI aggregation. Extend `evaluation_schema.py` with insert/read helpers while keeping raw video and SQLite outputs ignored.

**Tech Stack:** Python standard library plus existing detector dataclasses; no new third-party dependencies.

---

## Files

Create:

```text
modern_rebuild/src/ldw_modern/control_state.py
modern_rebuild/src/ldw_modern/evaluation_metrics.py
modern_rebuild/tests/test_control_state.py
modern_rebuild/tests/test_evaluation_metrics.py
```

Modify:

```text
modern_rebuild/src/ldw_modern/evaluation_schema.py
modern_rebuild/tests/test_evaluation_schema.py
modern_rebuild/README.md
```

## Task 1: Control Measurement And Alpha-Beta Filter

- [ ] Write tests for `measurement_from_detection` using detected, estimated, and missing lane sources.
- [ ] Write tests for alpha-beta center and heading updates with exact numeric values:

```text
center: x_prev=480.0, v_prev=12.0, dt=0.1, measurement=485.0
x_pred=481.2, residual=3.8, x_new=483.29, v_new=16.56

heading: x_prev=0.020, v_prev=-0.010, dt=0.1, measurement=0.016
x_pred=0.019, residual=-0.003, x_new=0.01735, v_new=-0.0136
```

- [ ] Implement `AlphaBetaConfig`, `LaneMeasurement`, `ScalarState`, `LaneControlState`, `predict_scalar`, `update_scalar`, `measurement_from_detection`, and `update_lane_state`.

## Task 2: Confidence And Warning Decision

- [ ] Write confidence tests:

```text
0.50 + small residual = 0.58
0.50 + small residual + fallback = 0.50
0.50 + missing measurement = 0.38
0.50 + large residual = 0.35
0.96 + recovery clamps to 1.00
0.05 - dropout clamps to 0.00
```

- [ ] Write warning tests:

```text
risk = 0.50 * 0.90 + 0.30 * 0.70 + 0.20 * 0.30 = 0.72
first high-risk frame -> caution
second consecutive high-risk frame -> warning
low-risk frame -> normal and high-risk streak resets
confidence 0.39 -> unknown even when risk is low
```

- [ ] Implement `ConfidenceConfig`, `state_residual`, `update_confidence`, `WarningConfig`, `WarningDecision`, `risk_score`, and `update_warning_state`.

## Task 3: Evaluation Metrics

- [ ] Write KPI aggregation tests from four synthetic frame records.
- [ ] Implement `FrameKpi`, `ControlFrameKpi`, `EvaluationSummary`, `evaluate_frame`, and `aggregate_kpis`.
- [ ] Ensure fallback never counts as detected-only success and unknown/dropout remains separate from normal.

## Task 4: SQLite Evidence Helpers

- [ ] Extend schema so `lane_states` stores center velocity, heading velocity, and state residual.
- [ ] Extend schema so `decisions` stores consecutive high-risk frame count.
- [ ] Add helpers:

```python
insert_frame_prediction(conn, run_id, sample_id, detector_name, result)
insert_lane_state(conn, run_id, sample_id, state)
insert_decision(conn, run_id, sample_id, decision)
upsert_evaluation_summary(conn, summary)
read_evaluation_summary(conn, run_id, sample_id, detector_name)
```

- [ ] Add tests for frame prediction JSON anchors, summary upsert/read, and CSV export.

## Task 5: Verification And Commit

Run:

```bash
cd modern_rebuild
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/python scripts/prepare_samples.py check --sources data/sources.csv --db outputs/sample_status.sqlite
```

Commit:

```bash
git add docs/superpowers/plans/2026-07-03-modern-control-evaluation-phase-c.md modern_rebuild
git commit -m "feat: add modern control-state evaluation"
```
