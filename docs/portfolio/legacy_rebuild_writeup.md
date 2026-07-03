# Portfolio Writeup

## Summary

I rebuilt a 2013 classical computer-vision lane departure warning algorithm into a modern Python
package. The original thesis implementation was OpenCV 2.x C/C++ code embedded in a PDF appendix.
The rebuild preserves the original decision logic for traceability and adds tests, a CLI, metrics CSV
export, visual overlays, generated sample clips, and explicit failure documentation.

## What Was Rebuilt

- Fixed ROI selection from the lower road region.
- Sobel X and Canny edge preprocessing.
- Standard Hough line extraction.
- Slope and distance based left/right lane selection.
- Vanishing-point estimation from two lanes.
- Missing-lane estimation from one detected lane.
- Digital fading-memory filtering for intermittent detection noise.
- Warning logic based on direction-vector slope and center-band lane position.

## Engineering Upgrades

- Split the original monolithic loop into small Python modules with typed dataclasses.
- Added deterministic unit tests for constants, preprocessing, geometry, filtering, warning logic,
  synthetic frame processing, and CLI image/video execution.
- Added reproducible synthetic samples and metrics export for portfolio evidence.
- Documented assumptions and limitations instead of overstating safety capability.

## Success Case

The generated `synthetic_straight.mp4` clip contains two clear straight lane markings inside the
original ROI. The pipeline detects both lanes, computes a vanishing point, draws the direction vector,
and exports per-frame metrics. Current metrics show 30/30 frames with two lanes and 0 warning
frames.

## Failure Case

The first direct Python port was also run on Udacity's `solidWhiteRight.mp4` sample. It returned two
lanes in only 11/221 frames and returned no lanes in 210/221 frames. Root cause: the original C code
used a fixed 150px distance gate on its source video, and the first port applied that same absolute
pixel threshold to a 960px-wide sample.

The improved rebuild keeps the original 150px threshold at 640px reference width and scales it by
input frame width. After that correction, the same Udacity sample returns two lanes in 221/221 frames
with 0 warning frames.

The algorithm is also expected to degrade on curves, heavy shadows, speed bumps, worn lane markings,
and non-calibrated camera positions. These are inherited limitations of the fixed-threshold,
fixed-ROI classical pipeline and should be used as comparison points for future v0.2 improvements.
