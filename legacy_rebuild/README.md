# Legacy LDW Rebuild Python Package

This package rebuilds a 2013 lane departure warning algorithm as a small, testable Python/OpenCV
project. It preserves the original classical computer-vision pipeline: ROI cropping, Sobel X edge
emphasis, Canny, standard Hough lines, slope/distance lane selection, vanishing-point estimation,
fading-memory filtering, and a two-frame warning gate.

This folder is the preserved baseline for comparison with `../modern_rebuild/`.

## Modules

- `config.py`: original constants as typed defaults.
- `preprocess.py`: grayscale, ROI, Sobel X, Canny.
- `hough.py`: Hough line conversion into image-space lines.
- `geometry.py`: lane selection, line intersection, missing-lane estimation.
- `filtering.py`: fading-memory filter and vanishing-point state.
- `warning.py`: direction-slope and center-band warning gate.
- `pipeline.py`: end-to-end frame processor.
- `visualize.py`: annotated overlays.
- `cli.py`: image/video commands and metrics CSV export.

## Setup

```bash
cd legacy_rebuild
python3.13 -m venv .venv
. .venv/bin/activate
pip install -e ".[dev]"
```

If `python3.13` is not available, use another Python 3.11+ interpreter that has compatible OpenCV
wheels.

## Generate Samples

```bash
python examples/synthetic_straight.py
```

## Run

```bash
python -m ldw_rebuild.cli image data/samples/synthetic_straight.jpg \
  --out outputs/synthetic_straight_annotated.jpg

python -m ldw_rebuild.cli video data/samples/synthetic_straight.mp4 \
  --out outputs/synthetic_straight_annotated.mp4 \
  --metrics outputs/synthetic_straight_metrics.csv

python -m ldw_rebuild.cli video data/samples/udacity_solidWhiteRight.mp4 \
  --out outputs/udacity_solidWhiteRight_annotated.mp4 \
  --metrics outputs/udacity_solidWhiteRight_metrics.csv
```

## Verify

```bash
pytest -q
ruff check .
```

Current local verification:

- `pytest -q`: 18 passed.
- `ruff check .`: all checks passed.
- `synthetic_straight.mp4`: 30/30 frames with 2 lanes, 0 warnings.
- `udacity_solidWhiteRight.mp4`: 221/221 frames with 2 lanes, 0 warnings.

The distance gate keeps the original 150px value at a 640px reference width, then scales it by input
frame width. This preserves the thesis setting for original-style videos while avoiding a false
failure on wider samples.
