# Comparison Video Phase E Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Generate auditable side-by-side videos that compare original input, legacy restoration, first modern detector, and improved modern control state on the same synthetic benchmark clips.

**Architecture:** Keep legacy code untouched and import it through a narrow adapter inside the modern comparison runner. Keep modern annotation separate from detection logic. The improved modern column should run the same detector output through control-state/evaluation hooks so the portfolio shows the difference between raw detection and control-aware interpretation.

**Tech Stack:** Python, OpenCV, NumPy, existing `ldw_rebuild` legacy package, existing `ldw_modern` profile/detector/control/evaluation modules.

---

## File Structure

- Create `modern_rebuild/src/ldw_modern/visualization.py`: modern overlay rendering for detector lanes, support segments, confidence, fallback, and control state.
- Create `modern_rebuild/src/ldw_modern/improved_detector.py`: contract-compatible wrapper around `SegmentFirstDetector`.
- Create `modern_rebuild/src/ldw_modern/comparison_video.py`: reusable video runner and metrics CSV writer.
- Create `modern_rebuild/scripts/generate_comparison_video.py`: CLI wrapper that adds both modern and legacy `src` paths.
- Create `modern_rebuild/tests/test_modern_visualization.py`: nonblank overlay tests.
- Create `modern_rebuild/tests/test_improved_detector.py`: detector contract and control/evaluation compatibility tests.
- Create `modern_rebuild/tests/test_comparison_video.py`: four-panel frame/video runner tests.
- Modify `README.md` and `modern_rebuild/README.md`: document generated comparison output command.

---

## Task 1: Modern Visualization

**Files:**
- Create: `modern_rebuild/src/ldw_modern/visualization.py`
- Test: `modern_rebuild/tests/test_modern_visualization.py`

- [x] **Step 1: Write failing visualization tests**

Add tests that build a synthetic `DetectionResult` with detected lanes and verify:

```python
annotated = annotate_modern_frame(frame, result, profile, title="first modern")
assert annotated.shape == frame.shape
assert int(np.count_nonzero(annotated - frame)) > 0
```

Also test an estimated/missing lane case:

```python
annotated = annotate_modern_frame(frame, fallback_result, profile, title="fallback")
assert annotated.shape == frame.shape
```

Run: `.venv/bin/python -m pytest tests/test_modern_visualization.py -q`
Expected: FAIL because `ldw_modern.visualization` does not exist.

- [x] **Step 2: Implement minimal renderer**

Implement:

```python
def annotate_modern_frame(frame, result, profile, state=None, decision=None, title="") -> np.ndarray
```

Renderer requirements:
- copy input frame,
- reconstruct lane polyline points from `LaneAnchors` and `profile.golden_evaluation.y_anchors_normalized`,
- draw detected lanes green/white, estimated lanes orange, missing lanes skipped,
- draw support segments in low-intensity cyan,
- draw title, lane source labels, confidence, fallback, optional state confidence and warning state.

- [x] **Step 3: Verify and commit**

Run:

```bash
cd modern_rebuild
.venv/bin/python -m pytest tests/test_modern_visualization.py -q
.venv/bin/ruff check .
```

Commit: `feat: add modern lane visualization`

---

## Task 2: Improved Detector Contract

**Files:**
- Create: `modern_rebuild/src/ldw_modern/improved_detector.py`
- Test: `modern_rebuild/tests/test_improved_detector.py`

- [x] **Step 1: Write failing contract tests**

Tests should prove:

```python
detector = ImprovedSegmentDetector()
result = detector.process_frame(frame, profile, frame_index=0)
assert isinstance(result, DetectionResult)
measurement = measurement_from_detection(result, profile)
state = update_lane_state(None, measurement, dt=1 / 30)
decision = update_warning_state(state, None, profile)
assert decision.frame_index == state.frame_index
```

Run: `.venv/bin/python -m pytest tests/test_improved_detector.py -q`
Expected: FAIL because `ImprovedSegmentDetector` does not exist.

- [x] **Step 2: Implement wrapper**

Implement a small wrapper that preserves the detector contract:

```python
@dataclass(frozen=True)
class ImprovedSegmentDetector:
    base: SegmentFirstDetector = SegmentFirstDetector()

    def process_frame(self, frame, profile, frame_index=0, previous=None) -> DetectionResult:
        return self.base.process_frame(frame, profile, frame_index=frame_index, previous=previous)
```

This is intentionally conservative. Later commits can improve candidate scoring without changing comparison/evaluation code.

- [x] **Step 3: Verify and commit**

Run:

```bash
cd modern_rebuild
.venv/bin/python -m pytest tests/test_improved_detector.py -q
.venv/bin/ruff check .
```

Commit: `feat: add improved detector contract`

---

## Task 3: Four-Column Comparison Runner

**Files:**
- Create: `modern_rebuild/src/ldw_modern/comparison_video.py`
- Test: `modern_rebuild/tests/test_comparison_video.py`

- [x] **Step 1: Write failing runner tests**

Tests should generate a 12-frame synthetic clip in `tmp_path`, call the runner, and verify:

```python
summary = run_comparison_video(input_path, profile_path, out_path, max_frames=3, metrics_path=metrics_path)
assert summary.frames_processed == 3
assert out_path.exists()
assert cv2.VideoCapture(str(out_path)).isOpened()
assert output_width == profile.resolution.width * 4
```

Metrics CSV must include at least:

```text
frame_index,legacy_warning,first_modern_left_source,first_modern_right_source,improved_warning_state,improved_confidence
```

Run: `.venv/bin/python -m pytest tests/test_comparison_video.py -q`
Expected: FAIL because `comparison_video.py` does not exist.

- [x] **Step 2: Implement runner**

Implement:

```python
@dataclass(frozen=True)
class ComparisonSummary:
    frames_processed: int
    output_path: Path
    metrics_path: Path | None

def run_comparison_video(input_path, profile_path, out_path, *, max_frames=None, metrics_path=None) -> ComparisonSummary
```

Runtime behavior:
- load `SampleProfile`,
- create one `LdwPipeline` instance per video,
- create `SegmentFirstDetector` and `ImprovedSegmentDetector`,
- keep separate `previous_detection`, `previous_state`, and `previous_decision`,
- build panels in order: original, legacy annotated, first modern annotated, improved modern annotated,
- concatenate with `cv2.hconcat`,
- write MP4 with source FPS and `(width * 4, height)`,
- write metrics rows for every processed frame.

Import legacy modules lazily inside the function after ensuring `legacy_rebuild/src` is on `sys.path`.

- [x] **Step 3: Verify and commit**

Run:

```bash
cd modern_rebuild
.venv/bin/python -m pytest tests/test_comparison_video.py -q
.venv/bin/ruff check .
```

Commit: `feat: add comparison video runner`

---

## Task 4: CLI, Docs, And Portfolio Evidence

**Files:**
- Create: `modern_rebuild/scripts/generate_comparison_video.py`
- Modify: `README.md`
- Modify: `modern_rebuild/README.md`

- [x] **Step 1: Write failing CLI smoke test**

Add a CLI smoke test in `modern_rebuild/tests/test_comparison_video.py` or a focused CLI test that runs:

```bash
.venv/bin/python scripts/generate_comparison_video.py \
  --input data/samples/syn_clear_01.mp4 \
  --profile data/profiles/syn_clear_01.json \
  --out outputs/comparison_syn_clear_01.mp4 \
  --metrics outputs/comparison_syn_clear_01.csv \
  --max-frames 5
```

Expected before implementation: FAIL because the script does not exist.

- [x] **Step 2: Implement CLI**

The script should add `modern_rebuild/src` and `../legacy_rebuild/src` to `sys.path`, parse `--input`, `--profile`, `--out`, `--metrics`, `--max-frames`, and call `run_comparison_video`.

- [x] **Step 3: Generate one local proof video**

Run:

```bash
cd modern_rebuild
.venv/bin/python scripts/generate_comparison_video.py \
  --input data/samples/syn_clear_01.mp4 \
  --profile data/profiles/syn_clear_01.json \
  --out outputs/comparison_syn_clear_01.mp4 \
  --metrics outputs/comparison_syn_clear_01.csv \
  --max-frames 30
```

The output MP4 and CSV should remain untracked unless a later commit explicitly promotes a small artifact.

- [x] **Step 4: Final verification and commit**

Run:

```bash
cd modern_rebuild
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
```

Commit: `feat: add comparison video cli`

---

## Self-Review

- Spec coverage: the plan covers original/legacy/first-modern/improved-modern video panels, isolated state, metrics CSV, CLI, and documentation.
- Placeholder scan: no task uses TBD/TODO language as implementation substitute.
- Type consistency: all public names match inspected code: `LdwPipeline`, `annotate_frame`, `SegmentFirstDetector`, `DetectionResult`, `measurement_from_detection`, `update_lane_state`, and `update_warning_state`.
