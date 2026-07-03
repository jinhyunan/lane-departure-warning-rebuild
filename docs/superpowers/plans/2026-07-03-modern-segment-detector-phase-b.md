# Modern Segment Detector Phase B Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add the first modern classical CV detector that uses profile ROI masking, `HoughLinesP` line segments, side-aware candidate scoring, lane fitting, and explicit detected/estimated/missing lane sources.

**Architecture:** Keep the foundation package import-light. Detector code lives in focused `ldw_modern` modules and depends on `numpy` plus `opencv-python-headless` through an optional `detector` extra. The detector returns explainable raw segments, selected lane fits, anchor coordinates, confidence, fallback flags, and simple evaluation-contract metrics.

**Tech Stack:** Python 3.11+, NumPy, OpenCV headless, pytest, ruff.

---

## File Structure

```text
modern_rebuild/src/ldw_modern/
  geometry.py
  roi.py
  segments.py
  lane_scoring.py
  segment_detector.py

modern_rebuild/tests/
  test_roi.py
  test_segments.py
  test_segment_detector.py
  test_detector_evaluation_contract.py
```

Modify:

```text
modern_rebuild/pyproject.toml
modern_rebuild/README.md
```

## Task 1: ROI And Geometry

- [ ] Write `test_roi.py` proving normalized trapezoid points convert to 960x540 pixel coordinates.
- [ ] Write `test_segments.py` proving `LineSegment` slope, length, fitted line, and anchors are deterministic.
- [ ] Run tests and observe failure because `ldw_modern.roi` and `ldw_modern.geometry` do not exist.
- [ ] Implement `Point`, `LineSegment`, `FittedLine`, `fit_line_from_points`, `x_at_y`, `anchors_for_line`, `roi_polygon`, and `apply_roi_mask`.
- [ ] Run ROI/geometry tests and verify pass.

## Task 2: HoughP Segments

- [ ] Write detector dependency test using a 960x540 synthetic frame with left yellow lane and right white lane.
- [ ] Run test and observe failure because detector dependencies/modules are missing.
- [ ] Add optional extra:

```toml
detector = [
  "numpy>=2.0,<3",
  "opencv-python-headless>=4.9,<6",
]
```

- [ ] Implement `PreprocessConfig`, `HoughPConfig`, `preprocess_edges`, and `detect_segments`.
- [ ] Install with `pip install -e ".[dev,detector]"`.
- [ ] Run segment tests and verify detected segments are in full-frame coordinates.

## Task 3: Segment Scoring And Detector

Use this first scoring model:

```text
score =
  0.25 * geometry
+ 0.20 * anchor_alignment
+ 0.15 * length
+ 0.15 * roi_position
+ 0.15 * color_support
+ 0.10 * temporal
- impossible_geometry_penalty
```

For Phase B, pair scoring is allowed to reject road-edge distractors:

```text
pair_score = left_score + right_score + lane_width_score + vanishing_y_score
```

- [ ] Add golden-frame anchor alignment when a profile golden frame matches `frame_index`.
- [ ] Add temporal proximity scoring when a previous detected lane is supplied.
- [ ] Group selected candidate support segments before fitting the final representative lane.
- [ ] Write `test_segment_detector.py` for a clear two-lane synthetic frame.
- [ ] Write road-edge distractor test: the true right lane must beat a parallel road-edge segment.
- [ ] Write one-lane fallback test: detected right lane plus estimated left lane, `fallback_used=True`.
- [ ] Run tests and observe failure.
- [ ] Implement `LaneFit`, `DetectionMetrics`, `DetectionResult`, `score_segment`, and `SegmentFirstDetector`.
- [ ] Run detector tests and verify pass.

## Task 4: Evaluation Contract

- [ ] Write `test_detector_evaluation_contract.py` proving fallback does not count as detected-only success.
- [ ] Implement simple metrics in `DetectionMetrics`: `detected_only_both_lane_pass`, `usable_state_pass`, `fallback_rate_frame`.
- [ ] Verify `detected` lanes and `estimated` lanes remain distinct.

## Task 5: Verification And Commit

Run:

```bash
cd modern_rebuild
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
.venv/bin/python - <<'PY'
import cv2, numpy as np
print("cv2", cv2.__version__)
print("numpy", np.__version__)
PY
```

Then commit:

```bash
git add docs/superpowers/plans/2026-07-03-modern-segment-detector-phase-b.md modern_rebuild
git commit -m "feat: add segment-first modern detector"
```

## Non-Goals

- No ML model in Phase B.
- No production ADAS safety claims.
- No tuning against one public road video.
- No mutation of `legacy_rebuild/`.
