# Modern Rebuild

This folder is the workspace for the modernized classical CV lane detection track.

The preserved restoration lives in `../legacy_rebuild/`. This folder must not mutate that baseline.
Phase 1 modernizes the detector by making input assumptions explicit before detector tuning starts.
The first implemented slice is the benchmark foundation:

- `data/sources.csv`: 20-sample case-first benchmark registry,
- `data/synthetic_sources.csv`: 20-sample deterministic generated benchmark registry,
- `data/profiles/*.json`: profile-bound ROI, intervals, golden anchors, and golden frames,
- `src/ldw_modern/source_registry.py`: source matrix validation,
- `src/ldw_modern/profile_schema.py`: JSON profile schema,
- `src/ldw_modern/golden_schema.py`: golden tolerance and strict/usable/fail evaluation helpers,
- `src/ldw_modern/evaluation_schema.py`: SQLite evidence schema,
- `src/ldw_modern/ml_adapter.py`: ML lane-point output adapter into the same detection contract,
- `src/ldw_modern/ml_lane_regressor.py`: lightweight learned lane regressor and JSON model IO,
- `scripts/prepare_samples.py`: acquisition lifecycle status CLI.
- `scripts/generate_synthetic_benchmark.py`: local generation for publishable comparison inputs.
- `scripts/train_ml_lane_regressor.py`: deterministic ML regressor training from generated samples.
- `scripts/generate_comparison_video.py`: four-panel video evidence generation.
- `scripts/summarize_comparison_metrics.py`: tracked portfolio table from ignored local metrics.

The detector work comes next and replaces infinite Hough-line selection with segment-first lane
evidence:

- input profile with ROI policy, expected geometry, and 10 golden frames,
- trapezoid ROI selected from the profile,
- `cv2.HoughLinesP` line segment candidates,
- segment ranking by geometry, length, temporal consistency, and color/brightness support,
- robust fit per lane side,
- fallback mirroring only when real segment support is missing,
- regression metrics against the profile-bound golden frames.

## Why The Data Contract Comes First

A fixed ROI can look correct on one camera setup and fail on another. This rebuild therefore records
ROI assumptions, usable clip intervals, case intervals, and golden labels per sample profile. The
detector is evaluated against those profile-bound labels rather than tuned only by visual overlay.

The 20-video registry is case-first, not random:

- clear baseline,
- straight highway,
- curve,
- shadow,
- night or low light,
- dazzle or glare,
- weak or missing lane line,
- road-edge distractor,
- urban complexity,
- legacy comparison anchor.

Raw video files are local inputs only. The public dataset registry records real benchmark families
without redistributing their videos. The synthetic registry and `syn_*.json` profiles are tracked so
comparison clips can be regenerated locally under `data/samples/` without committing MP4 files.
Weak or missing-line cases keep golden lane geometry for fallback/control evaluation, while
frame-level `scene_tags` identify when a rendered lane marking is absent.

## Setup

```bash
cd modern_rebuild
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev,detector]"
```

## Verify

```bash
python -m pytest -q
ruff check .
python scripts/prepare_samples.py check --sources data/sources.csv --db outputs/sample_status.sqlite
python scripts/generate_synthetic_benchmark.py \
  --samples-dir data/samples \
  --profiles-dir data/profiles \
  --manifest data/synthetic_sources.csv
python scripts/train_ml_lane_regressor.py \
  --samples-dir data/samples \
  --profiles-dir data/profiles \
  --out data/models/ml_lane_regressor.json
python scripts/generate_comparison_video.py \
  --input data/samples/syn_clear_01.mp4 \
  --profile data/profiles/syn_clear_01.json \
  --out outputs/comparison_syn_clear_01.mp4 \
  --metrics outputs/comparison_syn_clear_01.csv \
  --ml-model data/models/ml_lane_regressor.json \
  --max-frames 30
python scripts/summarize_comparison_metrics.py \
  --metrics-dir outputs \
  --out ../docs/portfolio/modern_comparison_metrics_snapshot.md
```

Current foundation verification:

- `python -m pytest -q`: 70 passed.
- `ruff check .`: all checks passed.
- `prepare_samples check`: 20 registered samples currently report `needs_manual_download`.
- `generate_synthetic_benchmark`: writes 20 ignored MP4 inputs plus 20 tracked `syn_*.json`
  profiles and `data/synthetic_sources.csv`.
- `train_ml_lane_regressor`: writes tracked `data/models/ml_lane_regressor.json`.
- `generate_comparison_video`: writes ignored local MP4/CSV evidence with original, legacy, first
  modern, and ML-backed improved modern panels.
- `summarize_comparison_metrics`: writes a tracked Markdown snapshot under `docs/portfolio/`.

## First Modern Detector

The first modern detector is intentionally still classical CV. It uses:

- profile-defined trapezoid ROI masking,
- Canny edge extraction inside the ROI,
- `cv2.HoughLinesP` line segments in full-frame coordinates,
- side-aware segment scoring with profile golden-frame anchor alignment,
- pair scoring to reject a right road-edge distractor when it violates expected lane width and
  vanishing geometry,
- grouped segment support for each selected lane fit,
- explicit lane source labels: `detected`, `estimated`, `missing`.

The detector tests cover a 960x540 synthetic frame with clear left/right lanes, a parallel
right-road-edge distractor that must lose to the true right lane, and a one-lane frame where the
missing side is labeled `estimated`. Estimated fallback contributes only to usable-state metrics,
not detected-only success.

## Improved Modern Control And Evaluation

The improved modern layer turns frame-level lane fits into auditable control state:

- alpha-beta filters for lane center and image-space heading proxy,
- confidence accumulation with recovery, fallback, inconsistency, and dropout penalties,
- `normal`, `caution`, `warning`, and `unknown` warning states with a two-frame high-risk gate,
- golden-frame KPI aggregation that separates detected-only performance from usable-state
  performance,
- SQLite helpers for frame predictions, lane states, warning decisions, and summary metrics.

This is the first point where the project becomes more than an overlay comparison: it can report
whether a lane was geometrically correct, whether fallback was used, whether confidence dropped, and
whether a warning decision came from a stable state.

## Comparison Video Evidence

The comparison runner builds four synchronized panels from the same input frame:

- original input,
- legacy restoration using `ldw_rebuild.pipeline.LdwPipeline`,
- first modern segment-first detector,
- improved modern control-state overlay with confidence and warning state.

The generated videos and metrics CSVs live under `outputs/` and remain local evidence artifacts.

## Metrics Table

Raw benchmark videos are not committed, so the tracked repository table starts with the available
implementation stages and is filled by regenerated evaluation outputs after local data acquisition.

| Version | Sample | Golden Both-Lane Pass | Distractor Rejection | Usable State Pass | Wrong High Confidence | p95 ms/frame |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| legacy restoration | udacity_solidWhiteRight | not evaluated | not evaluated | not evaluated | not evaluated | not evaluated |
| first modern classical CV | synthetic_profile_960x540 | covered by tests | covered by tests | covered by tests | 0 in test set | covered by tests |
| improved modern control | synthetic_profile_960x540 | covered by tests | covered by tests | covered by tests | covered by tests | covered by tests |

## Data Policy

Tracked:

- `data/sources.csv`
- `data/synthetic_sources.csv`
- `data/profiles/*.json`
- tests and source code

Ignored:

- `data/samples/**`
- `outputs/*.sqlite`
- `outputs/*.csv`
- `outputs/*.mp4`
- `outputs/evidence_frames/raw/**`

## ML Comparison Direction

The first ML slice is deliberately lightweight and reproducible. `ml_lane_regressor.py` learns an
affine correction from row-scan lane observations to profile anchor geometry, saves it as
`data/models/ml_lane_regressor.json`, and feeds predictions through `ml_adapter.py` into the same
`DetectionResult` contract used by classical evaluation.

The improved modern detector applies this ML regressor on every frame, then uses a segment-agreement
gate before accepting ML geometry. This is intentionally conservative: ML is visible in the metrics
as `ml_used`, `ml_accepted`, and `ml_confidence`, while the gate prevents a weak model from silently
degrading the classical baseline. A future UFLD/ONNX model can replace the lightweight regressor
behind the same adapter.

Design reference:

- `../docs/superpowers/specs/2026-07-03-modern-classical-cv-design.md`
- `../docs/superpowers/specs/2026-07-03-performance-control-evaluation-design.md`
- `../docs/superpowers/specs/2026-07-03-stratified-benchmark-dataset-design.md`

### ResNet-18 pilot split

From this directory, run `python scripts/prepare_tusimple_pilot.py` and then
`python scripts/split_tusimple_resnet18.py`. Read the resulting
`data/samples/tusimple/resnet18/{train,val,test}.jsonl` one record at a time.
Resolve each `raw_file` against `data/samples/tusimple/`. The paired `lanes`
and `h_samples` are the original pixel annotations.

The local pilot has 204 training clips, 52 validation clips and 64 official-test
clips. Training clips were grouped by source folder and selected for validation
by a stable hash of the clip path. The script verifies official annotations,
clip separation and decoded pixel overlap. Drive-session independence is unknown.
The 64 test clips were previously scored in the RowCNN pilot and can be used
for a paired comparison. The exact membership and manifest hashes are in
[data/splits/tusimple_resnet18.json](data/splits/tusimple_resnet18.json).

### Full TuSimple and VIL-100 for ResNet-18

The combined manifests use the full labeled TuSimple image set and a road-grouped selection from VIL-100. Resolve each `raw_file` and optional `annotation_file` and `mask_file` against `data/samples/`. Rows carry original image dimensions, a dataset name, a video identifier, and pixel coordinates in `lanes` at the heights in `h_samples`. A value of `-2` marks a missing coordinate. Read each image at its recorded size and transform coordinates with the image.

TuSimple keeps its original coordinates and official test membership. Pilot assignments are recorded in `pilot_split`. Seven training-source records have pixel-identical copies in the official test set, including one former pilot training image. The expanded manifests retain their test copies and omit their training-source copies. Evaluate newly trained models against this split. A checkpoint previously trained on the omitted pilot image has seen that test example. VIL-100 coordinates use the midpoint of each continuous lane-mask span at roughly 72 heights. Missing and disconnected spans are marked unknown. The released JSON declares 1920×1080 even for some smaller JPEGs. Sampling matching-resolution masks gives targets in the actual image coordinates. Rows preserve palette IDs and link to both the native JSON and the mask. Lower anchors may lie outside the annotated portion of a frame. Mask these missing targets during training. The manifests carry all lane instances, including adjacent lanes.

The VIL-100 test partition uses all 20 official test videos. Training-source trims sharing any test `RoadNNN` identifier are listed in `excluded_vil100.txt`. Validation uses Road022 and Road031 from the remaining training source. This local split is more restrictive than the authors' trim-level split. Report results by dataset and video because consecutive VIL-100 frames are correlated. [Split counts and manifest hashes](data/splits/resnet18_multisource.json)

From `modern_rebuild`, with Python 3.12 and a RAR-capable bsdtar:

~~~bash
pip install -e '.[datasets,detector]'
python scripts/prepare_tusimple_full_images.py
mkdir -p data/samples/vil100
curl -fLsS --retry 3 \
  'https://drive.usercontent.google.com/download?id=1EqdCV-8QKccQ0m3mSd7HuEPefTK7dzXS&export=download&confirm=t' \
  -o data/samples/vil100/dataset.rar
echo '8a317afd77be84b7cad8baee8edfb20e25d0ea521ce53b244a8a9281cfd4ae0d  data/samples/vil100/dataset.rar' | shasum -a 256 -c -
bsdtar -xf data/samples/vil100/dataset.rar -C data/samples/vil100
python scripts/prepare_vil100_resnet18.py
~~~

Use the generated `data/samples/resnet18_multisource/{train,val,test}.jsonl`. Images, masks and archives stay local. [TuSimple official download notice](https://github.com/TuSimple/tusimple-benchmark/issues/3) · [VIL-100 authors' release](https://github.com/yujun0-0/MMA-Net/tree/main/dataset)

### Front-camera temporal experiment

Three estimators predict the two ego boundaries at 13 image heights. A uses one frame, B blends A with bounded extrapolation from two earlier coordinate estimates, and C combines four spatial feature maps with a ConvGRU residual. The ResNet-18 ImageNet backbone is frozen in all three. The small prediction heads were trained on the Mac using PyTorch MPS. Each output includes a horizontal coordinate and a score for the presence of a reference at that height. These scores have not been calibrated as probabilities of being geometrically correct.

From `modern_rebuild`, generate the multisource manifests above and run:

~~~bash
pip install -e '.[front-camera,detector]'
python scripts/train_front_camera.py
python scripts/render_front_camera.py ../legacy_rebuild/data/samples/udacity_solidWhiteRight.mp4 outputs/front_camera/udacity.mp4
~~~

Rendering uses the included heads and downloads the standard torchvision ResNet-18 weights on first use. To use a new training run, add `--weights outputs/front_camera/heads.pt`. Inference consumes only past and current frames. The first three output frames warm up the history. Use `--stride` to adjust the sampling interval for another video.

A trained on 5,495 images. C learned its temporal correction on 2,522 four-frame windows from 26 VIL-100 training clips; A's weights stayed fixed. Windows require consecutive annotated samples in the same clip. The 582 validation windows select C's epoch and B's blend. The 1,940 test windows come from 20 held-out clips. A and C each ran eight epochs; validation selected epochs 7 and 1. We applied the same fixed gray rectangle to the current frame in 25% of training samples, with clean history. The artificial obstruction test measures short interruptions under this familiar mask and location.

| Test subset | Valid coordinates | A | B | C | C with current frame repeated |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original image | 22,611 | 28.00% | 28.01% | 28.69% | 28.56% |
| Original image, native lane-level occlusion flag | 11,688 | 31.52% | 31.68% | 32.22% | 32.09% |
| Covered image, coordinates inside rectangle | 7,551 | 49.24% | 51.37% | 50.95% | 49.98% |
| Original image, coordinate moved more than 3% of width across the window | 671 | 6.26% | 6.71% | 7.15% | 6.86% |

The numerator counts a reported coordinate (presence score at least 0.5) within 3% of image width of the label. All valid labeled coordinates enter the denominator. Native occlusion is annotated per lane, so the corresponding row includes visible points on partially occluded lanes. The motion subset covers changes in image coordinates. Fork-specific recovery delay still needs labeled fork events. Splits and checkpoints were fixed before reporting test comparisons. B's strongest positive validation weight was 0.25, although 0 scored higher. C exceeded A on 13 of 20 original clips. Repeating the current frame for C narrows the original-image difference to 0.13 percentage points attributable to changing the history input. No departure-event metric was measured.

[Full metrics, coordinate errors, coverage and per-video results](../docs/portfolio/front_camera_metrics.json)

### Learning a spatial distribution for each lane position

The heatmap CNN jointly processes grayscale bands at 13 heights, a yellow-color cue, and normalized image coordinates. It learns 96 lateral bins plus a missing-reference class for each side and height. Training uses soft position targets, horizontal shifts and flips. The checkpoint was selected by coordinate F1 on 582 validation windows after 16 epochs on the existing 5,495 training images. F1 includes predictions at locations with missing reference labels in its precision denominator. A 0.5 presence threshold is fixed across experiments.

On the previously evaluated VIL-100 test windows, current-frame recall within 3% of image width rose from 28.69% for the earlier ConvGRU to 76.39%. Precision was 51.66%. Rapidly moving anchors reached 36.51% recall. Artificially covered anchors reached 52.07%. The mask has the same normalized rectangle as the prior comparison with minor edge rounding at the new input width. These are project-specific coordinate metrics. Missing references are not sufficient to establish that a lane is absent.

We also tested transferring the previous frame's predictions with forward/backward checked Lucas–Kanade optical flow. A validation-only weight sweep selected 0.25. Alignment gave 76.33% recall on original frames and 52.15% inside the artificial obstruction. Direct blending without flow gave 55.87% inside the obstruction but only 33.53% for rapid motion on clean frames. The single-frame heatmap is the simpler default. A separate score of the fixed heatmap on the 2,718 non-pilot TuSimple test clips gave 95.84% recall and 93.49% precision. The TuSimple ego-lane labels use the same camera-center selection heuristic as training. Performance on departure events and on new cameras remains open.

Run from this directory using the front-camera environment and multisource manifests:

~~~bash
python scripts/train_lane_heatmap.py
python scripts/evaluate_lane_flow.py
python scripts/score_heatmap_tusimple.py
python scripts/render_lane_heatmap.py ../legacy_rebuild/data/samples/udacity_solidWhiteRight.mp4 outputs/front_camera/heatmap/udacity.mp4
~~~

The renderer uses the included weights. For a fresh run pass `--weights outputs/front_camera/heatmap/deployment.pt`. It draws both current-frame and flow-aligned estimates. [Measurements and validation history](../docs/portfolio/lane_heatmap_metrics.json)

### Trunk-based model experiments

Start each experiment from the current `main` on a short-lived `exp/<hypothesis>` branch. Record the baseline, validation manifest, hypothesis and decision. Merge reproducible findings into main even when a candidate does not earn promotion. Select deployment weights and thresholds separately from merging the experiment code. Reserve test evaluation for a candidate selected on validation.

The first experiment sweeps the current heatmap's reporting threshold on the VIL-100 validation videos and checks predictions without a derived reference against the native palette mask. Run `python scripts/audit_heatmap_validation.py` from this directory. It produces a report and review image in `outputs/front_camera/validation_audit/`. A point outside the annotated mask can reflect either an unsupported prediction or missing annotation. Raising the threshold to 0.7 improves validation F1 but lowers recall, so the deployed threshold stays at 0.5 for the fixed-recall objective. [Audit results](../docs/portfolio/heatmap_validation_audit.json)
