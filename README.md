# Lane Departure Warning — a 2013 thesis, rebuilt with 2026 discipline

![legacy restoration in action](docs/media/ldw_hero_legacy.gif)

In 2013 I wrote my bachelor thesis: a real-time lane departure warning algorithm in
OpenCV 2.x C/C++, validated on real road footage. Thirteen years later I came back to
that code — the only surviving copy was the printed appendix of the thesis PDF — and
asked a harder question than "does it still work":

> **Can I restore it faithfully, measure exactly where its 2013 assumptions break,
> and then modernize it one evidenced decision at a time?**

That is what this repository is. Not a prettier lane overlay — an engineering audit
of my own 13-year-old algorithm, with tests, metrics, and honest failure cases.

![four-panel comparison: legacy warns, modern stays calm](docs/media/ldw_4panel_yellowleft.gif)

*Four panels, same frames (public Udacity clip): **original** → **legacy restoration**
(2013 logic; note the false "Warning!" flickers) → **first modern** (profiled ROI +
line segments) → **improved modern** (control-state evaluation + a lightweight ML lane
regressor that runs on every frame but is only accepted through a segment-agreement
gate — on out-of-domain road footage it is correctly rejected).*

The work is intentionally split into two tracks:

- `legacy_rebuild/`: a faithful Python/OpenCV restoration of the 2013 classical CV algorithm.
- `modern_rebuild/`: the next modernization track, starting with profiled ROI selection,
  `HoughLinesP` line segments, golden-frame ranking, and regression validation.

The portfolio narrative is not just "lane detection works." It is: restore the original algorithm,
identify where its assumptions fail, then modernize one design decision at a time with evidence.
The modern track now starts with a data/profile/evaluation contract so improvements are measured
against explicit input assumptions rather than only judged by visual overlays.

## Warning-event replay and films

A five-round replay study reduced unmatched marking-proximity alerts from **9 to 3** on 60 scorable seconds of held-out driving. Both policies matched 4 of 6 reference events. Median onset delay increased from 0.05 to 0.25 seconds. These references measure camera-image proximity to lane markings. Real departure and driver-intent labels remain open.

[Interactive project page and English/Korean films](https://jinhyun-an.dev/ldw/#warning-replay) · [Harness, sample definition and per-clip evidence](modern_rebuild/data/experiments/warning_replay/README.md) · [English film](docs/portfolio/warning-replay/warning-en.mp4) · [한국어 영상](docs/portfolio/warning-replay/warning-ko.mp4)

## Imported Source

- Original PDF: `source/2026-04-22_lane_departure_warning_algorithm_final.pdf`
- Extracted text: `source/2026-04-22_lane_departure_warning_algorithm_final.txt`
- Integrity check: `source/SHA256SUMS.txt`

The source PDF is a 49-page thesis titled "Practical Lane Departure Warning Algorithm Based on Lane Slope Estimation." The appendix contains an OpenCV 2.x C/C++ implementation using ROI selection, Sobel, Canny, Hough transform, slope/distance-based lane filtering, vanishing point estimation, fading memory filtering, and warning logic.

## Repository Structure

```text
lane_departure_warning_algorithm_rebuild/
├─ legacy_rebuild/       # preserved Python restoration of the thesis algorithm
├─ modern_rebuild/       # workspace for the profiled segment-first modern track
├─ source/               # original thesis PDF, extracted text, SHA256
├─ docs/
│  ├─ legacy/            # restoration plan, algorithm notes, evaluation
│  ├─ modern/            # modernization notes
│  ├─ portfolio/         # portfolio-facing writeups
│  └─ superpowers/       # design specs and implementation plans
└─ README.md
```

## Legacy Rebuild

- Fixed ROI extraction from the lower road image: 80% width, 30% height, x offset 15%, y offset 60%.
- Sobel X, Canny, and standard Hough transform preprocessing.
- Slope and bottom-midline distance filtering for left/right lane candidates.
- Vanishing-point estimation from two lanes.
- Missing-lane estimation from one detected lane using fixed vanishing height and lane-width offset.
- Fading-memory filtering for intermittent vanishing-point noise.
- Warning logic using direction-vector slope and two-frame persistence.
- CLI processing for images and videos with annotated output and metrics CSV.
- Resolution-aware lane-distance filtering: the original 150px candidate distance threshold is
  preserved at 640px reference width and scaled for wider input videos.

Setup and verification:

```bash
cd legacy_rebuild
python3.13 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
pytest -q
ruff check .
```

Generate deterministic samples and run the CLI:

```bash
python examples/synthetic_straight.py
python -m ldw_rebuild.cli image data/samples/synthetic_straight.jpg \
  --out outputs/synthetic_straight_annotated.jpg
python -m ldw_rebuild.cli video data/samples/synthetic_straight.mp4 \
  --out outputs/synthetic_straight_annotated.mp4 \
  --metrics outputs/synthetic_straight_metrics.csv
```

## Validation Snapshot

Verified on this machine with Python 3.13:

- `pytest -q`: 18 passed.
- `ruff check .`: all checks passed.
- Synthetic clip: 30/30 frames produced a vanishing point, 30/30 frames returned 2 lanes, 0 warnings.
- Public road sample `udacity_solidWhiteRight.mp4`: 221/221 frames returned 2 lanes, 0 warnings.

Root-cause note: an earlier direct port used the original 150px lane-distance threshold as an
absolute value for every resolution. That was too strict for the 960px-wide Udacity sample and
produced only 11/221 two-lane detections. Scaling the threshold from the original 640px reference
width restores the intended behavior without changing the original 640px default.

## Sample Data

- Generated local samples: `legacy_rebuild/data/samples/synthetic_straight.jpg`,
  `synthetic_straight.mp4`, `synthetic_one_lane.mp4`.
- Public sample: `legacy_rebuild/data/samples/udacity_solidWhiteRight.mp4`.
  Source: Udacity `CarND-LaneLines-P1`, `test_videos/solidWhiteRight.mp4`, MIT License.
- Modern benchmark raw videos: intentionally ignored under `modern_rebuild/data/samples/**`.
  The tracked registry is `modern_rebuild/data/sources.csv`; profiles and golden labels live under
  `modern_rebuild/data/profiles/`.
- Reproducible synthetic benchmark: `modern_rebuild/data/synthetic_sources.csv` and
  `modern_rebuild/data/profiles/syn_*.json` are tracked; `modern_rebuild/data/samples/syn_*.mp4`
  is regenerated locally and ignored.
- Real-road comparison demos: public Udacity `solidWhiteRight`, `solidYellowLeft`, and `challenge`
  clips are processed into four-panel comparison videos under `modern_rebuild/outputs/`. New raw
  downloads and derived MP4/CSV outputs remain local artifacts; the tracked evidence note is
  `docs/portfolio/real_road_comparison_evidence.md`.

## Modern Foundation

The first modern implementation slice builds the benchmark contract before detector tuning:

- 20-video source registry with CULane, BDD100K, TuSimple, and Udacity quotas.
- 20-video generated synthetic benchmark with two clips each for clear baseline, straight highway,
  curve, shadow, night/low-light, glare, weak/missing lane lines, road-edge distractors, urban
  complexity, and legacy anchors.
- Profile JSON schema for ROI policy, expected geometry, usable interval, case interval, and 10
  golden frames.
- Golden geometry helpers for strict/usable/fail lane-anchor evaluation.
- SQLite tables for acquisition status and later frame prediction, lane-state, decision, and metric
  evidence.
- `prepare_samples` CLI that reports local acquisition lifecycle state without committing raw data.

Setup and verification:

```bash
cd modern_rebuild
python3 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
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

The public registry and the synthetic benchmark serve different portfolio purposes. Public datasets
show that the target cases are grounded in real benchmark families, while the generated benchmark
creates redistributable, deterministic inputs for side-by-side videos and regression evidence.
This keeps the repository publishable without losing the ability to reproduce the comparison.
The comparison video has four columns: original frame, legacy restoration, first modern segment
detector, and improved modern control-state overlay.
The ML baseline is applied through a lightweight learned lane regressor trained from the synthetic
benchmark. Its output is converted into the same bottom/mid/top `DetectionResult` geometry, then
guarded by a segment-agreement gate in the improved modern column. Future UFLD/ONNX outputs can
reuse the same adapter and evaluation pipeline.

## Row CNN experiment

A compact PyTorch CNN now learns the position of lane markings from horizontal image strips. On ten held-out synthetic clips it localized all 154 visible lane sides within the strict profile tolerance. On the labeled Udacity clip it passed 1 of 18 sides. The CNN is available through the comparison CLI as an optional checkpoint. [Results and reproduction](docs/portfolio/row_cnn.md)

## Docs

- Legacy rebuild plan: `docs/legacy/2026-07-02_python_rebuild_plan.md`
- Legacy algorithm notes: `docs/legacy/algorithm_notes.md`
- Legacy evaluation protocol: `docs/legacy/evaluation_protocol.md`
- Legacy portfolio writeup: `docs/portfolio/legacy_rebuild_writeup.md`
- Modern comparison metrics snapshot: `docs/portfolio/modern_comparison_metrics_snapshot.md`
- Real-road comparison evidence: `docs/portfolio/real_road_comparison_evidence.md`
- Modernization design: `docs/superpowers/specs/2026-07-03-modern-classical-cv-design.md`
- Modern performance/control design:
  `docs/superpowers/specs/2026-07-03-performance-control-evaluation-design.md`
- Modern benchmark design:
  `docs/superpowers/specs/2026-07-03-stratified-benchmark-dataset-design.md`

## Portfolio Positioning

This is an engineering-quality reconstruction of a classical CV algorithm, not a production ADAS
system. The portfolio value is in traceable progression: preserving the original algorithmic intent,
isolating testable geometry/filtering units, adding reproducible CLI outputs, documenting assumptions,
and then improving those assumptions in `modern_rebuild/`.
