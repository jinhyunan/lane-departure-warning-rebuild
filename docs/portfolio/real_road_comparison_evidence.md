# Real-Road Comparison Evidence

The synthetic benchmark remains useful for reproducible regression tests, but the portfolio demo
also needs actual road footage. This evidence set applies the same four-panel comparison pipeline to
public Udacity road videos:

1. original frame
2. legacy restoration
3. first modern segment detector
4. improved modern control-state overlay with ML gate metadata

## Source Videos

The videos come from the public Udacity `CarND-LaneLines-P1` repository, which is MIT licensed.
Raw videos are kept as local evidence artifacts instead of being added as new tracked payloads.
The tracked registry for these demo clips is `modern_rebuild/data/real_road_sources.csv`; the
existing `modern_rebuild/data/sources.csv` remains the separate 20-sample benchmark registry.

| Sample | Source URL | Local path | Frames | Resolution |
| --- | --- | --- | ---: | --- |
| `udacity_solidWhiteRight` | `https://github.com/udacity/CarND-LaneLines-P1/blob/master/test_videos/solidWhiteRight.mp4` | `legacy_rebuild/data/samples/udacity_solidWhiteRight.mp4` | 221 | 960x540 |
| `udacity_solidYellowLeft` | `https://github.com/udacity/CarND-LaneLines-P1/blob/master/test_videos/solidYellowLeft.mp4` | `legacy_rebuild/data/samples/udacity_solidYellowLeft.mp4` | 681 | 960x540 |
| `udacity_challenge` | `https://github.com/udacity/CarND-LaneLines-P1/blob/master/test_videos/challenge.mp4` | `legacy_rebuild/data/samples/udacity_challenge.mp4` | 251 | 1280x720 |

## Generated Comparison Outputs

The MP4 and CSV files are ignored local artifacts under `modern_rebuild/outputs/`.

| Sample | Output video | Metrics CSV | Output size |
| --- | --- | --- | --- |
| `udacity_solidWhiteRight` | `comparison_real_udacity_solidWhiteRight.mp4` | `comparison_real_udacity_solidWhiteRight.csv` | 3840x540 |
| `udacity_solidYellowLeft` | `comparison_real_udacity_solidYellowLeft.mp4` | `comparison_real_udacity_solidYellowLeft.csv` | 3840x540 |
| `udacity_challenge` | `comparison_real_udacity_challenge.mp4` | `comparison_real_udacity_challenge.csv` | 5120x720 |

## Metric Snapshot

| Sample | Frames | ML Used | ML Accepted | Legacy Warning Frames | Improved Fallback | Improved States |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `udacity_challenge` | 251 | 1.000 | 0.000 | 0/251 | 0.000 | caution, normal, unknown |
| `udacity_solidWhiteRight` | 221 | 1.000 | 0.000 | 0/221 | 0.000 | caution, normal |
| `udacity_solidYellowLeft` | 681 | 1.000 | 0.000 | 24/681 | 0.000 | caution, normal |

## Interpretation

The improved modern column runs the lightweight ML regressor on every real-road frame. However, the
model was trained only on generated benchmark samples, so the segment-agreement gate rejects its
geometry on these real-road clips. The video overlay now prints `ml rejected <confidence>` in the
improved panel. That is intentional: the portfolio claim is not that this lightweight model is a
production lane detector, but that ML outputs are integrated through a measurable adapter and guarded
before they can override the classical segment detector.

This is a better portfolio message than forcing ML geometry onto the road: it shows domain-shift
awareness, provenance tracking, and a fail-safe handoff back to the classical detector/control state.

## Rebuild Commands

```bash
cd .

curl -L --fail \
  https://raw.githubusercontent.com/udacity/CarND-LaneLines-P1/master/test_videos/solidYellowLeft.mp4 \
  -o legacy_rebuild/data/samples/udacity_solidYellowLeft.mp4

curl -L --fail \
  https://raw.githubusercontent.com/udacity/CarND-LaneLines-P1/master/test_videos/challenge.mp4 \
  -o legacy_rebuild/data/samples/udacity_challenge.mp4

cd modern_rebuild

.venv/bin/python scripts/generate_comparison_video.py \
  --input ../legacy_rebuild/data/samples/udacity_solidWhiteRight.mp4 \
  --profile data/profiles/udacity_solidWhiteRight.json \
  --out outputs/comparison_real_udacity_solidWhiteRight.mp4 \
  --metrics outputs/comparison_real_udacity_solidWhiteRight.csv \
  --ml-model data/models/ml_lane_regressor.json

.venv/bin/python scripts/generate_comparison_video.py \
  --input ../legacy_rebuild/data/samples/udacity_solidYellowLeft.mp4 \
  --profile data/profiles/udacity_solidYellowLeft.json \
  --out outputs/comparison_real_udacity_solidYellowLeft.mp4 \
  --metrics outputs/comparison_real_udacity_solidYellowLeft.csv \
  --ml-model data/models/ml_lane_regressor.json

.venv/bin/python scripts/generate_comparison_video.py \
  --input ../legacy_rebuild/data/samples/udacity_challenge.mp4 \
  --profile data/profiles/udacity_challenge.json \
  --out outputs/comparison_real_udacity_challenge.mp4 \
  --metrics outputs/comparison_real_udacity_challenge.csv \
  --ml-model data/models/ml_lane_regressor.json
```
