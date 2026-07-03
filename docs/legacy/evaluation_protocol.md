# Evaluation Protocol

This project does not claim production-grade ADAS accuracy. Evaluation is designed to show whether
the reconstructed classical algorithm behaves reproducibly and where it fails.

## Metrics

- Processing FPS on the local machine.
- Lane detection availability: percentage of frames with 0, 1, or 2 returned lane lines.
- Warning persistence: number of warning events after the two-frame warning gate.
- Vanishing-point stability: mean and standard deviation of x/y coordinates on straight sections.
- Qualitative failure taxonomy: shadow, curved road, speed bump, low contrast, extra road marking.

## v0.1 Acceptance Criteria

- `pytest -q` passes: current run, 18 passed.
- `ruff check .` passes: current run, all checks passed.
- Synthetic straight-lane test detects 2 lanes: current CLI metrics, 30/30 frames.
- Synthetic one-lane test estimates the missing lane: covered by `test_pipeline_synthetic.py`.
- CLI processes one image and one short video without crashing: verified on generated samples.
- README contains original algorithm summary, limitations, setup, usage, and reproducibility commands.
- Portfolio writeup includes one success case and one failure case.

## Current Evidence

| Sample | Frames | 2-lane frames | 0-lane frames | Warning frames | Interpretation |
| --- | ---: | ---: | ---: | ---: | --- |
| `synthetic_straight.mp4` | 30 | 30 | 0 | 0 | Controlled success case. |
| `udacity_solidWhiteRight.mp4` | 221 | 221 | 0 | 0 | Real-road sample after resolution-aware distance scaling. |

## Root-Cause Finding

The first Python rebuild treated the original 150px line-distance threshold as a universal absolute
value. That matched original-style 640px synthetic frames but rejected valid lines in the 960px-wide
Udacity sample. The fix keeps 150px at 640px reference width and scales the candidate-distance gate
by frame width.

## Sample Policy

Synthetic samples are generated locally and can be committed if small enough. Public road videos
must be documented with source URL, license, frame count, resolution, and reason for inclusion before
they are used in portfolio screenshots.
