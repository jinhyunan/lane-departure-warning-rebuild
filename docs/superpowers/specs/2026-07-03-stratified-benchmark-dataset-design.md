# Stratified Benchmark Dataset Design

## Purpose

This spec defines the 20-video benchmark for the modern lane departure warning rebuild. The benchmark
exists to avoid tuning the detector against one familiar sample. It provides a case-first evaluation
matrix, source registry, acquisition lifecycle, and golden-frame sampling policy.

The raw videos are not normal repository artifacts. The repository tracks source metadata, profiles,
golden labels, and evaluation outputs that can be regenerated from local data.

## Portfolio Message

The benchmark is not a random collection of videos. It is a stratified 20-sample evaluation matrix
designed to test baseline visibility, geometric variation, lighting degradation, false-lane
distractors, missing-lane cases, and legacy comparability.

The intended claim is:

> I did not tune the detector against one video. I built a case-based benchmark across public driving
> datasets, with profile-specific ROI assumptions, golden-frame labels, SQLite-backed evaluation, and
> control-state metrics.

## Source Mix

The benchmark uses a balanced-public source mix:

```text
CULane:   8 videos
BDD100K:  6 videos
TuSimple: 5 videos
Udacity:  1 video
Total:   20 videos
```

Source roles:

```text
TuSimple:
  clean highway baseline

CULane:
  challenge cases such as shadow, night, dazzle, curve, weak or missing line

BDD100K:
  broader real-world diversity across weather, time of day, and urban driving

Udacity:
  legacy rebuild comparison anchor
```

Reference pages:

- CULane: https://xingangpan.github.io/projects/CULane.html
- TuSimple benchmark: https://github.com/TuSimple/tusimple-benchmark/blob/master/doc/lane_detection/readme.md
- BDD100K: https://bair.berkeley.edu/blog/2018/05/30/bdd/
- Udacity Advanced Lane Lines: https://github.com/udacity/CarND-Advanced-Lane-Lines

## Case-First Stratification

The benchmark is selected case-first:

```text
10 cases x 2 samples = 20 videos
```

Dataset quotas are then fitted inside the case matrix:

```text
clear_baseline:
  TuSimple 2

straight_highway:
  TuSimple 2

curve:
  CULane 1 + BDD100K 1

shadow:
  CULane 1 + BDD100K 1

night_or_low_light:
  CULane 1 + BDD100K 1

dazzle_or_glare:
  CULane 1 + BDD100K 1

weak_or_no_line:
  CULane 2

road_edge_distractor:
  CULane 1 + BDD100K 1

urban_complex:
  BDD100K 1 + CULane 1

legacy_anchor:
  Udacity 1 + TuSimple 1
```

Totals:

```text
CULane 8
BDD100K 6
TuSimple 5
Udacity 1
```

Each sample declares a primary case and optional secondary cases.

```json
{
  "sample_id": "culane_shadow_01",
  "dataset": "CULane",
  "primary_case": "shadow",
  "secondary_cases": ["weak_marking"],
  "profile_id": "culane_shadow_01_profile"
}
```

## Golden Frame Count

Each video contributes 10 golden frames:

```text
20 videos x 10 golden frames = 200 golden frames
```

This is large enough to support a serious portfolio claim while staying small enough for manual
review and profile-bound labeling.

## Hybrid Golden Sampling

Each sample uses hybrid golden-frame sampling:

```text
5 frames:
  uniform sampling over the usable clip interval

5 frames:
  uniform sampling inside the case-focused interval
```

Profile example:

```json
{
  "golden_sampling": {
    "strategy": "hybrid",
    "uniform_count": 5,
    "case_focused_count": 5,
    "case_focused_rule": "uniform_within_case_interval"
  }
}
```

This balances general clip behavior and targeted case behavior. Uniform frames catch ordinary
stability issues. Case-focused frames test the condition that motivated the sample.

## Intervals

Profiles store frame index and timestamp for usable clips and case intervals.

```json
{
  "usable_clip": {
    "start_frame": 0,
    "end_frame": 900,
    "start_time_sec": 0.0,
    "end_time_sec": 30.0
  },
  "case_interval": {
    "start_frame": 240,
    "end_frame": 420,
    "start_time_sec": 8.0,
    "end_time_sec": 14.0,
    "reason": "right road-edge distractor is visible while ego-lane marking remains visible"
  }
}
```

Golden frames also store both frame index and timestamp.

```json
{
  "frame_index": 300,
  "timestamp_sec": 10.0,
  "sampling_type": "case_focused",
  "primary_case": "road_edge_distractor",
  "scene_tags": ["road_edge_distractor", "clear_lane_visible"]
}
```

The human judgment is limited to selecting the interval where the case is visible. Frame selection
inside the interval is deterministic.

## Tracked And Ignored Data

Tracked in git:

```text
modern_rebuild/data/sources.csv
modern_rebuild/data/profiles/*.json
modern_rebuild/scripts/prepare_samples.py
modern_rebuild/scripts/adapters/*.py
README metrics table
docs/superpowers/specs/*.md
```

Ignored from git:

```text
modern_rebuild/data/samples/**
modern_rebuild/outputs/*.sqlite
modern_rebuild/outputs/evidence_frames/raw/**
```

Raw video files must not be committed. The repository should publish source metadata, profiles, and
reproducible evaluation outputs rather than redistributing source datasets.

## Source Registry

`sources.csv` is the benchmark design registry and the source of truth for intended sample coverage.

Minimum fields:

```text
sample_id
dataset
primary_case
secondary_cases
source_url
license
download_mode
local_path
profile_path
publish_policy
target_status
notes
```

Example row:

```text
sample_id,dataset,primary_case,secondary_cases,source_url,license,download_mode,local_path,profile_path,publish_policy,target_status,notes
culane_shadow_01,CULane,shadow,weak_marking,https://xingangpan.github.io/projects/CULane.html,research-only,manual,data/samples/culane_shadow_01.mp4,data/profiles/culane_shadow_01.json,no-raw-video,registered,Use local copy after dataset access approval.
```

`sources.csv` stores intent. SQLite stores observed execution evidence.

## Acquisition Lifecycle

Each sample moves through this lifecycle:

```text
registered:
  sources.csv and profile manifest include the sample

needs_manual_download:
  source/license/procedure is known but raw video is missing from local_path

present:
  raw video exists at local_path

validated:
  observed frame count, fps, resolution, and duration match profile metadata

labeled:
  usable_clip, case_interval, and 10 golden frames are present in the profile

evaluated:
  pipeline has written SQLite, summary CSV, and README metrics outputs
```

Exceptional states:

```text
blocked_license:
  access or license does not support use in this project

rejected_quality:
  resolution, frame quality, or ego-lane visibility is insufficient

replaced:
  a better sample was selected for the same case
```

## Dataset Adapter Stubs

The project should provide dataset adapter stubs instead of pretending every public dataset can be
downloaded with one command.

```text
modern_rebuild/scripts/
  prepare_samples.py
  adapters/
    udacity.py
    tusimple.py
    culane.py
    bdd100k.py
```

Responsibilities:

```text
prepare_samples.py:
  read sources.csv
  dispatch adapter checks
  report acquisition lifecycle status

udacity adapter:
  support direct-public small sample download when permitted

tusimple / culane / bdd100k adapters:
  print manual acquisition notes
  validate expected local_path
  inspect frame count, resolution, fps, and duration
```

The stubs should make data assumptions visible:

```text
- is the sample registered?
- does the raw video exist locally?
- does metadata match the profile?
- what manual acquisition step is needed?
```

## SQLite Run State

SQLite records observed sample status and validation evidence.

```text
sample_status_runs
- run_id
- sample_id
- observed_status
- checked_at
- local_file_exists
- observed_width
- observed_height
- observed_fps
- observed_frame_count
- validation_errors_json
```

The split is intentional:

```text
sources.csv = benchmark design registry
SQLite = benchmark execution evidence
```

## Reporting

The benchmark reports by dataset and by case.

By dataset:

```text
CULane
BDD100K
TuSimple
Udacity
```

By case:

```text
clear_baseline
straight_highway
curve
shadow
night_or_low_light
dazzle_or_glare
weak_or_no_line
road_edge_distractor
urban_complex
legacy_anchor
```

README should include a compact table showing sample readiness and evaluation coverage. The table
uses these columns:

```text
Case
Sample Count
Sources
Labeled Frames
Evaluated Frames
Notes
```

## Testing Implications

Implementation should add tests before behavior code:

- `sources.csv` schema validation,
- source quota validation for CULane, BDD100K, TuSimple, and Udacity,
- case matrix validation for 10 cases x 2 samples,
- hybrid golden sampling frame-index generation,
- interval frame and timestamp consistency,
- adapter status mapping for missing, present, validated, blocked, and rejected samples,
- `.gitignore` validation that raw samples and SQLite outputs are ignored.

## Boundaries

- Do not commit raw video files.
- Do not claim benchmark results for samples that are not evaluated.
- Do not hide manual acquisition behind a fake downloader.
- Do not treat dataset license or access status as implementation detail.
- Do not let dataset quota replace case coverage.
