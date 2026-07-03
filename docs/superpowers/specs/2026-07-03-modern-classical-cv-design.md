# Modern Classical CV Lane Detection Design

## Purpose

This portfolio project keeps the 2013 thesis rebuild as a faithful restoration and adds a separate
modernization track. The story is:

1. Restore the original classical CV lane departure warning algorithm in Python.
2. Improve the classical CV pipeline with current engineering judgment.
3. Add IPM/bird's-eye geometry after the classical baseline is explainable.
4. Compare against a modern segmentation/deep-learning lane perception approach last.

The first modernization step focuses on actual lane-line detection quality. The current restored
pipeline can report two detected lanes while the right overlay may not match the visible right ego
lane. That happens because standard Hough lines represent infinite image-space lines, and the
restoration extends the chosen line to the vanishing point for display. The improved track should
prefer real detected line segments and only use geometric mirroring as fallback.

This algorithm design is paired with two detailed companion specs:

- `2026-07-03-performance-control-evaluation-design.md`: defines golden geometry pass/fail,
  detection versus usable-state metrics, dual confidence, alpha-beta state estimation, warning state
  logic, and SQLite evaluation evidence.
- `2026-07-03-stratified-benchmark-dataset-design.md`: defines the 20-sample benchmark, public
  dataset mix, case-first stratification, hybrid golden-frame sampling, source registry, acquisition
  lifecycle, and raw-data handling policy.

## Portfolio Narrative

The modernization narrative must explain why each engineering choice exists.

The restored algorithm uses fixed ROI ratios and a standard Hough-line workflow. That is historically
faithful, but it creates two modern engineering problems:

1. A fixed ROI can work on the original camera setup while changing detection quality on a different
   input video. The modern version should therefore make ROI selection explicit as an input-condition
   policy rather than hiding it as one global constant.
2. A standard Hough line is an infinite line parameterized by slope/distance. The original algorithm
   then extends selected lines to a vanishing point and uses that intersection as the driving-center
   cue. This is useful for the 2013 thesis logic, but it can draw a plausible-looking line that does
   not correspond to the actual visible lane marking.

The Phase 1 portfolio message is:

> I preserved the 2013 restoration, then modernized the classical CV pipeline by making input
> assumptions explicit. ROI is selected through a sample/profile policy because fixed ROI ratios make
> detection sensitive to camera setup. Lane evidence is collected through real line segments rather
> than infinite Hough lines. A golden-frame based ranking model selects among candidate segments, and
> regression tests preserve improvements as the detector evolves.

This keeps the work grounded in explainable classical computer vision while showing progress beyond
the original thesis implementation.

## Folder Structure

The repository should be reorganized so the restored version and modern version are clearly separate:

```text
lane_departure_warning_algorithm_rebuild/
├─ legacy_rebuild/
│  ├─ src/
│  ├─ tests/
│  ├─ data/
│  └─ outputs/
├─ modern_rebuild/
│  ├─ src/
│  ├─ tests/
│  ├─ data/
│  └─ outputs/
├─ source/
│  └─ original thesis artifacts
├─ docs/
│  ├─ legacy/
│  ├─ modern/
│  ├─ portfolio/
│  └─ superpowers/specs/
└─ README.md
```

`legacy_rebuild/` is treated as a preserved baseline. Modern implementation work happens in
`modern_rebuild/` so comparisons can be made without mutating the restoration.

## Phase 1 Scope: Profiled Segment-First Classical CV

The first modern detector should use a profiled, segment-first classical CV pipeline:

1. Select ROI from an explicit input profile. The first profile can use a trapezoid road prior, with
   profile fields documenting resolution, ROI source points, expected lane-width range, and golden
   frame labels.
2. Preprocess the ROI using grayscale, optional color masks, blur, and Canny.
3. Detect actual line segments with `cv2.HoughLinesP`.
4. Classify segments into left/right lane candidates by slope sign and position.
5. Score candidate segments using:
   - geometry/position consistency with the input profile,
   - segment length,
   - bottom intercept near expected ego-lane boundary,
   - ROI position,
   - temporal proximity to previous accepted lane,
   - color/brightness support.
6. Rank candidates against lightweight golden-frame labels. The evaluation label format is defined in
   the companion performance-control spec and uses profile-level bottom/mid/top y anchors with
   frame-level x positions rather than dense pixel masks.
7. Fit one representative line per side using grouped segment endpoints and robust line fitting.
8. Draw detected lane lines from observed/fitted segment support, not from a mirrored vanishing point.
9. Use missing-lane mirroring only as a clearly labeled fallback when one side has insufficient support.
10. Add regression tests so later tuning does not silently reintroduce road-edge selection or
    mirroring-as-detection behavior.

The goal is not to make a production ADAS model. The goal is to show that the author understands why
the restoration fails visually and can replace brittle line selection with a measurable, explainable
classical CV improvement.

## Data Flow

```text
frame
-> input profile
-> ROI policy
-> ROI crop
-> edge/color preprocessing
-> HoughLinesP segments
-> segment filtering
-> left/right scoring and golden-frame ranking
-> robust fit per side
-> temporal smoothing
-> warning/evaluation metrics
-> annotated output
```

The modern result object should expose both raw segments and accepted lane fits. This keeps the
pipeline explainable: a reviewer can see what was detected, what was rejected, and why the final lane
was selected.

## Input Profile Format

Use one profile file per sample video. The profile should contain ROI policy, expected lane geometry,
golden evaluation anchors, usable clip intervals, case intervals, and golden-frame labels. This is
intentional: the portfolio should show that ROI selection is an explicit input-condition assumption,
not a hidden global constant, and that ranking quality is evaluated against profile-bound golden
frames.

The first profile format should be JSON for simple standard-library parsing:

```json
{
  "sample_id": "udacity_solidWhiteRight",
  "video_path": "data/samples/udacity_solidWhiteRight.mp4",
  "resolution": {"width": 960, "height": 540},
  "roi_policy": {
    "type": "trapezoid",
    "points_normalized": {
      "bottom_left": [0.08, 0.95],
      "bottom_right": [0.95, 0.95],
      "top_left": [0.42, 0.58],
      "top_right": [0.58, 0.58]
    }
  },
  "expected_geometry": {
    "lane_width_bottom_px_range": [280, 520],
    "vanishing_y_px_range": [240, 340]
  },
  "golden_evaluation": {
    "y_anchors_normalized": {
      "bottom": 0.92,
      "mid": 0.76,
      "top": 0.60
    },
    "tolerance": {
      "x_ratio": 0.03,
      "min_px": 18,
      "max_px": 35,
      "top_relaxed_multiplier": 1.5
    }
  },
  "golden_frames": [
    {
      "frame_index": 0,
      "timestamp_sec": 0.0,
      "sampling_type": "uniform",
      "scene_tags": ["clear_lane_visible"],
      "left_lane": {
        "bottom_x": 210,
        "mid_x": 360,
        "top_x": 500
      },
      "right_lane": {
        "bottom_x": 815,
        "mid_x": 660,
        "top_x": 545
      },
      "notes": "straight road, visible ego-lane boundaries"
    }
  ]
}
```

The golden-frame labels are not universal truth for every camera. They are compact regression targets
for a specific sample profile. The benchmark spec defines 20 videos with 10 golden frames per sample:
5 uniformly sampled frames and 5 case-focused frames sampled within a profile-defined case interval.

## Metrics

Phase 1 should report these metrics for each sample video:

- frames processed,
- ROI policy and profile name,
- frames with left/right detected support,
- frames using missing-lane fallback,
- golden both-lane detected pass rate,
- usable lane-state pass rate,
- distractor rejection rate,
- wrong high-confidence count,
- lane fit stability at fixed y positions,
- segment count before and after filtering,
- p95 processing latency,
- visual evidence frames for success and failure cases.

For the Udacity `solidWhiteRight.mp4` sample, the key qualitative target is that the right overlay
tracks the visible right ego-lane boundary rather than a road-edge or mirrored artifact.

## Testing Strategy

Tests should be added before implementation:

- profile loading test for a trapezoid ROI policy,
- synthetic frame where HoughP segments align with left/right lane markings,
- synthetic frame with extra road-edge segment that should lose to the true right lane by score,
- golden-frame anchor-label test where the accepted right lane must land near expected bottom/mid/top
  x positions,
- one-lane frame where fallback is marked as estimated,
- metrics test proving detected and estimated lanes are counted separately,
- confidence accumulator and warning state-machine tests,
- SQLite schema and summary export tests,
- regression check that `legacy_rebuild/` behavior is not modified by modern work.

## Implementation Boundaries

- Do not replace the preserved legacy package in place.
- Do not claim production lane detection or ADAS safety.
- Do not introduce deep learning in Phase 1.
- Do not hide ROI assumptions in code constants; document them in an input profile.
- Do not use missing-lane mirroring when enough real segment support exists.
- Do not treat a golden frame label as a universal truth for every camera; use it as a profile-bound
  regression target.
- Keep visual overlays explicit: detected lanes and estimated fallback lanes must use different
  labels/colors.

## Open Implementation Decisions

The next implementation plan should choose the exact Phase 1 scoring formula. A practical first
scoring model is:

```text
score = geometry_position_weight
      + length_weight
      + bottom_intercept_weight
      + ROI_position_weight
      + temporal_consistency_weight
      + color_support_weight
      - impossible_geometry_penalty
```

The weights should start simple and be evaluated against the 20-sample stratified benchmark described
in the companion dataset spec. Tuning must not optimize only for `udacity_solidWhiteRight.mp4`.
