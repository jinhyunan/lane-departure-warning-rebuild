# Performance, Control, and Evaluation Design

## Purpose

This spec defines how the modern rebuild measures improvement over the restored 2013 lane
departure warning algorithm. The restored baseline can report that two lane-like lines were returned
for every frame, but that does not prove that the displayed lines match the real ego-lane markings.

The modern track must therefore evaluate three things separately:

1. Whether detected lane fits match profile-bound golden geometry.
2. Whether false lane candidates, especially right road-edge distractors, are rejected.
3. Whether noisy frame-level measurements become a stable control state before warning decisions.

The goal is not production ADAS validation. The goal is an auditable perception-control evaluation
pipeline suitable for a portfolio project.

## Portfolio Message

The legacy rebuild measures whether a lane-like line was returned. The modern rebuild measures
whether the returned lane is geometrically correct, whether false lane candidates are rejected, and
whether noisy detections produce a stable control state.

This turns the project from a visual lane overlay demo into a measurable pipeline:

```text
line-segment measurement
-> lane fit
-> golden geometry evaluation
-> alpha-beta state estimation
-> confidence accumulation
-> risk-scored warning state
-> SQLite-backed evidence
```

## KPI Structure

The project reports detection performance and control-state performance separately.

### Primary Detection KPIs

- `golden_both_lane_detected_pass_rate`: frames where both detected left/right lanes pass golden
  geometry without relying on fallback.
- `right_lane_pass_rate`: frames where the accepted right lane matches the golden right ego-lane
  geometry.
- `distractor_rejection_rate`: frames tagged with a lane distractor where the selected lane still
  matches the golden ego-lane geometry.
- `distractor_failure_count`: frames tagged with a lane distractor where a wrong high-confidence
  lane is selected.
- `wrong_high_confidence_count`: frames where golden geometry fails while measurement confidence is
  high.

These are primary because the known restoration problem is not raw availability. It is a plausible
right-lane overlay that may not match the visible lane marking.

### Secondary Control-State KPIs

- `usable_lane_state_pass_rate`: frames where the final lane state is usable, including explicitly
  labeled fallback estimates.
- `fallback_rate`: frames where at least one side uses estimated rather than detected lane support.
- `lane_center_error_mean`: mean absolute lane-center error at the selected evaluation anchor.
- `heading_error_mean`: mean image-space heading proxy error.
- `lane_center_jitter`: frame-to-frame variation of filtered lane center.
- `state_dropout_count`: frames where state confidence is low enough to return `unknown`.
- `p95_processing_ms`: 95th percentile processing latency.

Fallback must not count as detected performance. It can only contribute to usable-state performance.

## Golden Evaluation

Golden labels are profile-bound regression targets, not universal truth for every camera. Each sample
profile defines fixed y anchors and per-frame x positions.

```json
{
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
  }
}
```

The tolerance is resolution-aware:

```text
tolerance_px = clamp(frame_width * 0.03, min=18px, max=35px)
```

Each golden frame stores x positions only, because y anchors are shared by the profile.

```json
{
  "frame_index": 300,
  "timestamp_sec": 10.0,
  "sampling_type": "case_focused",
  "primary_case": "road_edge_distractor",
  "scene_tags": ["road_edge_distractor", "clear_lane_visible"],
  "left_lane": {
    "bottom_x": 210,
    "mid_x": 360,
    "top_x": 500
  },
  "right_lane": {
    "bottom_x": 815,
    "mid_x": 660,
    "top_x": 545
  }
}
```

Golden pass levels:

```text
strict_pass:
  bottom_x, mid_x, and top_x are within tolerance

usable_pass:
  bottom_x and mid_x are within tolerance
  top_x is within 1.5x tolerance

fail:
  bottom_x or mid_x is outside tolerance
```

The bottom and mid anchors carry the main evaluation because top-lane evidence is often weaker near
the vanishing region.

## False-Lane Evaluation

False-lane pressure is represented with scene tags rather than separate negative-lane coordinates in
Phase 1.

```json
{
  "scene_tags": ["right_road_edge_distractor"]
}
```

Evaluation rules:

```text
distractor_rejection_pass:
  scene_tags contains right_road_edge_distractor
  AND final right lane passes the golden right-lane corridor

distractor_failure:
  scene_tags contains right_road_edge_distractor
  AND final right lane fails the golden corridor
  AND right lane source is detected
  AND right measurement confidence is high
```

This keeps labeling cost low while still making the right-lane false-positive problem explicit.

## Lane Source Semantics

Every accepted lane has a source:

```text
detected:
  supported by actual line segments in the current frame

estimated:
  inferred from the other side, prior state, or profile geometry

missing:
  no usable lane information
```

Reported performance is dual:

```text
detected-only performance:
  detected lanes only

usable-state performance:
  detected plus explicitly labeled estimated/fallback lanes
```

Example:

```text
left_source = detected
right_source = estimated
detected_only_both_lane_pass = false
usable_state_pass = true
fallback_used = true
```

## Confidence Model

The modern rebuild separates measurement confidence from state confidence.

```text
measurement_confidence:
  current-frame lane evidence strength

state_confidence:
  temporal confidence in the filtered lane state
```

Confidence thresholds:

```text
high:   >= 0.70
medium: >= 0.40 and < 0.70
low:    < 0.40
```

Frame-level confidence schema:

```json
{
  "confidence": {
    "left_measurement": 0.84,
    "right_measurement": 0.37,
    "lane_state": 0.72
  }
}
```

Key derived metrics:

```text
wrong_high_confidence_count:
  golden fail AND measurement_confidence >= 0.70

usable_low_measurement_count:
  measurement_confidence < 0.40
  AND state_confidence >= 0.70
  AND usable_state_pass is true

state_dropout_count:
  state_confidence < 0.40
```

## Alpha-Beta State Estimator

The state estimator tracks two image-space variables:

```text
lane_center:
  ego-lane center x position

heading_proxy:
  image-space slope of the lane center line
```

The heading proxy is not a physical yaw angle. It is an image-space control proxy until camera
calibration and IPM are added in a later phase.

```text
center_bottom = (left_bottom_x + right_bottom_x) / 2
center_top = (left_top_x + right_top_x) / 2

heading_proxy = (center_top - center_bottom) / (bottom_y_px - top_y_px)
```

The alpha-beta filter uses balanced gains:

```text
alpha = 0.55
beta = 0.12
```

Update equations:

```text
predict:
  x_pred = x_prev + v_prev * dt
  v_pred = v_prev

update:
  residual = measurement - x_pred
  x_new = x_pred + alpha * residual
  v_new = v_pred + beta * residual / dt
```

The same structure is applied to `lane_center` and `heading_proxy`.

Missing measurements:

```text
x_new = x_pred
v_new = v_pred * decay
state_confidence decreases
```

## State Residual

State confidence recovers only when a measurement exists and the measurement is consistent with the
predicted alpha-beta state.

```text
center_residual =
  abs(measured_center_x - predicted_center_x) / lane_half_width_px

heading_residual =
  abs(measured_heading_proxy - predicted_heading_proxy) / heading_scale

state_residual =
  0.70 * center_residual
+ 0.30 * heading_residual
```

Residual interpretation:

```text
state_residual < 0.30:
  small residual, confidence recovery

0.30 <= state_residual < 0.70:
  medium residual, confidence hold or slight decay

state_residual >= 0.70:
  large residual, inconsistency penalty
```

## Confidence Accumulator

State confidence is a bounded state variable, not a per-frame score.

Initial parameters:

```text
initial_confidence = 0.50
recovery_rate = +0.08
inconsistency_penalty = -0.15
fallback_penalty = -0.08
dropout_penalty = -0.12
```

Update policy:

```text
if measurement exists and residual is small:
  confidence += recovery_rate

if measurement exists but residual is medium:
  confidence holds or decays slightly

if measurement exists and residual is large:
  confidence -= inconsistency_penalty

if fallback is used:
  confidence -= fallback_penalty

if measurement is missing:
  confidence -= dropout_penalty

confidence = clamp(confidence, 0.0, 1.0)
```

This prevents one good frame from immediately creating high confidence and one missing frame from
immediately creating an unknown state.

## Warning Decision

The warning output is a quad-state decision:

```text
normal:
  state confidence is sufficient and risk is low

caution:
  risk is moderate or a high-risk condition has appeared for one frame

warning:
  high-risk condition persists for the required consecutive-frame gate

unknown:
  state confidence is too low for a reliable decision
```

Risk score:

```text
risk_score =
  0.50 * normalized_center_offset
+ 0.30 * normalized_heading_risk
+ 0.20 * low_confidence_risk
```

`normalized_heading_risk` is derived from the absolute heading proxy against a profile-level heading
risk scale. The heading proxy remains image-space geometry until IPM or camera calibration is added.

State decision thresholds:

```text
state_confidence < 0.40:
  unknown

risk_score < 0.40:
  normal

0.40 <= risk_score < 0.70:
  caution

risk_score >= 0.70 for 2 consecutive frames:
  warning
```

The two-frame gate preserves the restored thesis idea of warning persistence while extending it into
a confidence-aware state machine.

## SQLite Evaluation Schema

SQLite is the source of truth for execution evidence. It stores frame-level measurements, state
estimates, decisions, and summary metrics.

```text
samples
- sample_id
- video_path
- width
- height
- fps
- profile_id

profiles
- profile_id
- roi_policy_json
- golden_eval_json
- created_at

golden_frames
- sample_id
- frame_index
- timestamp_sec
- sampling_type
- scene_tags_json
- left_bottom_x
- left_mid_x
- left_top_x
- right_bottom_x
- right_mid_x
- right_top_x

frame_predictions
- sample_id
- frame_index
- processing_ms
- left_source
- right_source
- left_measurement_confidence
- right_measurement_confidence
- detected_only_pass
- usable_state_pass
- distractor_rejection_pass
- wrong_high_confidence

lane_states
- sample_id
- frame_index
- center_x
- center_velocity
- heading_proxy
- heading_velocity
- state_confidence
- state_residual

decisions
- sample_id
- frame_index
- risk_score
- warning_state
- consecutive_high_risk_frames

evaluation_summary
- sample_id
- golden_both_lane_detected_pass_rate
- usable_lane_state_pass_rate
- distractor_rejection_rate
- fallback_rate
- wrong_high_confidence_count
- lane_center_jitter
- p95_processing_ms
```

## Portfolio Outputs

SQLite remains the detailed evidence store. The portfolio also exports a summary CSV and README table.

```text
modern_rebuild/outputs/
  ldw_eval.sqlite
  summary_metrics.csv
  evidence_frames/
    success_frame_*.jpg
    failure_frame_*.jpg
```

README table columns:

```text
Version
Sample
Golden Both-Lane Pass
Distractor Rejection
Usable State Pass
Wrong High Confidence
p95 ms/frame
```

## Testing Implications

Implementation should add tests before behavior code:

- golden tolerance calculation with resolution-aware clamping,
- strict, usable, and fail golden pass classifications,
- detected-only versus usable-state metric separation,
- distractor-tag evaluation,
- alpha-beta update for lane center and heading proxy,
- confidence recovery, fallback penalty, dropout penalty, and clamp behavior,
- warning state transitions for normal, caution, warning, and unknown,
- SQLite schema creation and summary export.

## Boundaries

- Do not count fallback as detected performance.
- Do not call image-space heading a physical yaw angle.
- Do not treat `unknown` as `normal`.
- Do not tune metrics against one sample only.
- Do not commit raw videos or generated SQLite outputs as normal source artifacts.
