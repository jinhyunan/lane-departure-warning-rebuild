# Warning-event replay at 10 Hz

This offline harness evaluates a camera-image **marking-proximity proxy**. It pairs the same frozen [round-three heatmap](../heatmap_five/README.md) with two causal warning rules. It also replays the restored Hough pipeline at the same sample cadence as a contextual comparator. Neither policy changes the legacy defaults.

## Reference and denominator

VIL-100 supplies manually annotated lane instances and ten sampled frames per second. The input manifests use original-resolution masks aligned with the images. At 86% of image height, a known left or right ego marking within 12% of image width of the image center makes a frame positive. A negative requires both ego markings and neither close. Other frames are unknown. These image-space references do not encode wheel position, calibration, driver intent or a vehicle crossing time. [VIL-100 paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Zhang_VIL-100_A_New_Dataset_and_a_Baseline_Model_for_Video_ICCV_2021_paper.pdf)

Group consecutive positive frames into events. Group consecutive active alarm frames into alarm episodes. Match once per event using onset within the interval or up to two samples before it, with overlap required. Extra/retriggered episodes count as unmatched. Ignore reference-unknown time, clip both interval series at each continuous scorable span, and preserve the detector's causal state through missing reference labels. A model abstention cannot detect an event. The report includes the scorable exposure, unmatched count, seconds active on negative references, missed events, signed median onset delay for matches and model abstentions. The per-hour field scales this short exposure arithmetically.

## Five validation rounds

The baseline triggers immediately with confidence ≥0.5 and distance ≤0.12W. The five families test confidence, temporal confirmation, entry distance, release hysteresis and a joint search. Each candidate starts at the latest accepted policy. Reject a change if it loses matched events or increases unmatched episodes or negative alarm time. Require strict improvement in at least one measure. Order qualifying candidates by hits, unmatched episodes, negative alarm time and abstentions. The six validation clips yield 40 scorable seconds and just one reference event. Validation unmatched episodes fell from six to one after persistence and to zero after hysteresis.

Freeze the selected 3-sample entry, 0.12W entry distance and 0.125W release distance. The comparison uses twenty test videos on roads disjoint from validation. Of 200 seconds, 60 seconds in six clips had enough geometry to score; 140 seconds were excluded. The lane model was evaluated on these roads in earlier work. This is a held-out policy comparison, not a new driving trial.

| Test policy | Hits / events | Misses | Unmatched episodes | Alarm seconds on negative frames | Median onset delay |
|---|---:|---:|---:|---:|---:|
| Restored Hough, sampled at 10 Hz | 4 / 6 | 2 | 22 | 4.2 | 0.10 s |
| Immediate heatmap rule | 4 / 6 | 2 | 9 | 0.9 | 0.05 s |
| Selected heatmap rule | 4 / 6 | 2 | 3 | 0.1 | 0.25 s |

All six eliminated unmatched episodes came from Road033 Trim005. Both policies still missed its two reference intervals. The two heatmap rules emitted zero unknown samples during scored test time. The selected rule trades 0.20 seconds of median delay for fewer retriggers on this short sample.

## Reproduce

From the modern_rebuild directory, the scored replay only needs the standard library and the checked-in traces.

```sh
PYTHONPATH=src python scripts/evaluate_warning_replay.py
```

With the project's sample manifests, images, PyTorch and OpenCV installed, rebuild traces or render a local road clip.

```sh
python scripts/prepare_warning_replay.py
python scripts/render_warning_replay.py path/to/input.mp4 outputs/warning-replay.mp4
```

Each compressed trace records source-frame number, reference x values from the masks, the two image-only predictions (x, confidence), and the legacy alarm. The trace header pins the weights hash and sampling cadence. [Per-clip scores, selection decisions and all candidates](report.json) · [Replay traces](traces.json.gz)

To replay independent reviewed labels for these clips, use `--reviewed labels.json --output reviewed-report.json`. The schema is a JSON object keyed by clip, then original source-frame number as a string, mapping to true, false or null. Provide explicit values for every sampled frame. All validation and test scoring then uses the supplied labels.
