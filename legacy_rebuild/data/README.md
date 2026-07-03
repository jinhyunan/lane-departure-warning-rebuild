# Data

Do not commit large raw videos. Place local samples under `data/samples/`.

Recommended validation set for the first rebuild:

- 3 synthetic generated clips for deterministic tests.
- 2 short public or self-recorded straight-lane clips.
- 1 clip with worn/occluded lane markings.
- 1 clip with a failure case such as a speed bump, strong shadow, or curved road.

Record source, license, frame count, resolution, and reason for inclusion in this file before using
any sample in portfolio screenshots.

## Included Local Samples

The repository can generate deterministic local samples with:

```bash
python examples/synthetic_straight.py
```

Generated files are written under `data/samples/`:

- `synthetic_straight.jpg`: two clear straight lanes.
- `synthetic_straight.mp4`: 30-frame two-lane clip for CLI verification.
- `synthetic_one_lane.mp4`: 30-frame one-lane clip for missing-lane estimation checks.

## Public Sample Used Locally

- File: `data/samples/udacity_solidWhiteRight.mp4`
- Source: `https://github.com/udacity/CarND-LaneLines-P1`
- Direct file path: `test_videos/solidWhiteRight.mp4`
- License: MIT License, Copyright (c) 2016-2019 Udacity, Inc.
- Local metadata: 221 frames, 25 FPS, 960x540, 2.5 MB.
- Reason for inclusion: short real-road straight-lane clip for transfer testing against a different
  camera geometry.
- Observed result after resolution-aware distance scaling: 221/221 frames returned 2 lanes and 0
  warning frames.
- Root-cause note: before scaling the original 150px distance threshold from the 640px reference
  width, this 960px-wide sample only returned 2 lanes in 11/221 frames.
