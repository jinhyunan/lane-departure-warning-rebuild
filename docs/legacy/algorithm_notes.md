# Algorithm Notes

## Original Logic Preserved

The rebuild follows the thesis appendix and text:

1. Convert frame to grayscale.
2. Crop a fixed ROI: 80% width, 30% height, x offset 15%, y offset 60%.
3. Emphasize vertical lane edges with Sobel X.
4. Run Canny with thresholds 200 and 300.
5. Run standard Hough transform with rho 1, theta 1 degree, threshold 50.
6. Select one negative-slope and one positive-slope line near the bottom reference point.
7. Compute a vanishing point when two lanes are visible.
8. Estimate the missing lane from fixed vanishing-point height and lane-width offset when only one
   lane is visible.
9. Stabilize the vanishing point with a digital fading-memory filter.
10. Trigger warning only after two consecutive warning detections.

## Deliberate Rebuild Decisions

- The C appendix has a validity-test inconsistency: the function comment says it checks estimated
  and measured values, but the return labels appear inverted against the thesis table. The Python
  rebuild follows the thesis text: measurements within epsilon are treated as valid; large innovations
  reinitialize the filter.
- The original center-band warning uses `MIDLINE_X +/- 0.2`, which is wider than the phrase
  "center 20%" in the prose. The rebuild preserves the appendix-style default as
  `center_band_ratio=0.20` on each side of the configured midline.
- The original C code uses a 150px distance gate when selecting lane candidates near the bottom
  reference point. The rebuild preserves 150px at a 640px reference width and scales it for wider
  frames, because the gate is an image-space pixel distance rather than a camera-invariant quantity.
- The result is a portfolio reconstruction, not a production ADAS component.

## Known Limitations

- Fixed camera position, ROI, Hough threshold, lane width, and vanishing-point height assumptions.
- Straight/flat road bias.
- Sensitive to shadows, worn lane markings, road arrows, speed bumps, and curves.
- No camera calibration, inverse perspective mapping, or time-to-lane-crossing model in v0.1.
