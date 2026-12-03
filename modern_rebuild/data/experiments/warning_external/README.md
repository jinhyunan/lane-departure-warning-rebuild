# External false-warning audit

The original VIL100 pilot had 60 scorable seconds, including **36 seconds with a negative reference**. This follow-up locks the same heatmap weights and both policy configurations. It adds 46 VIL100 clips and evaluates all 1,000 logs across six cities in the independent Argoverse 2 Sensor dataset. The two datasets have different references and separate denominators. AV2 exposure sums across short logs (about 16 seconds each); state is reset between logs. It is not a continuous long-trip endurance test.

## External road results

Of **16,011.8 sampled seconds** (4:26:52), **4,601.7 seconds** had an evaluable map-based reference. Negative exposure totaled **4,378.0 seconds (1:12:58)**, across 640 logs. A confirmed onset requires an observed inactive-to-active switch while both consecutive samples have an independent negative reference. The immediate and selected rules used identical image observations.

| Endpoint | Immediate | Selected |
|---|---:|---:|
| New onsets observed across consecutive negative samples | 683 | 275 |
| New onsets per negative hour | 561.63 | 226.13 |
| Seconds active on negative references | 305.9 | 183.0 |
| Active runs on negative references, including carry-in | 956 | 341 |
| Seconds of abstention on negative references | 357.0 | 356.8 |
| Unmatched episodes (including retriggers) | 1011 | 343 |
| Matched proximity events | 89 | 61 |
| Missed proximity events | 52 | 80 |
| Median onset delay among matches (seconds) | 0.2 | 0.3 |
| Active at independently mapped lane transitions | 10 | 7 |

Both rules were evaluated against **141 proximity events** and, separately, **51 sustained lateral reassignments** to an adjacent mapped lane. The change in onset rate per negative hour was -335.50; a paired log bootstrap gave a 95% percentile interval of [-383.71, -287.95]. The change in matched proximity recall had a log-bootstrap interval of [-26.83, -13.28] percentage points. The calculation resamples whole logs 4,000 times with a fixed seed. Roads, camera equipment and cities can be shared across logs, so these intervals describe this dataset.

The three-sample rule reduced false onsets but detected fewer proximity events. The equal hit count in the pilot did not generalize. We retain both rules for research replay and have not promoted the three-sample rule for driving use.

The selected rule had fewer onsets in 233 logs, more in 24, and the same count in 743, including logs with no eligible samples. The median delay only covers matched intervals. In particular, raw delay changes can reflect differences in which events are matched. Scored abstentions: 380.4 → 380.1 seconds. “Active at transition” is a state check at the first sample with stable membership in an adjacent mapped lane and does not establish advance warning.

### Cities

| City | Logs | Negative seconds | Confirmed onsets | Onsets per negative hour | Matched / total events |
|---|---:|---:|---:|---:|---:|
| ATX | 31 | 90.1 | 9 → 5 | 359.6 → 199.78 | 6 → 4 / 8 |
| DTW | 117 | 493.7 | 103 → 35 | 751.06 → 255.22 | 19 → 15 / 27 |
| MIA | 354 | 2008.0 | 268 → 113 | 480.48 → 202.59 | 30 → 20 / 53 |
| PAO | 22 | 131.4 | 24 → 8 | 657.53 → 219.18 | 2 → 2 / 2 |
| PIT | 350 | 969.9 | 148 → 56 | 549.33 → 207.86 | 24 → 13 / 39 |
| WDC | 126 | 684.9 | 131 → 58 | 688.57 → 304.86 | 8 → 7 / 12 |

### Source partitions

| AV2 partition | Logs | Negative seconds | Confirmed onsets | Matched / total events |
|---|---:|---:|---:|---:|
| test | 150 | 723.4 | 150 → 54 | 11 → 6 / 20 |
| train | 700 | 3028.9 | 448 → 192 | 63 → 44 / 100 |
| val | 150 | 625.7 | 85 → 29 | 15 → 11 / 21 |

These partition names belong to the AV2 benchmark. No AV2 images were used to train the project model, select thresholds or set the persistence rule. All six cities and all source partitions were included regardless of performance.

### Exclusions

ambiguous_or_unmapped: 2,193.7 s, duplicate_input: 0.4 s, incomplete_markings: 3,997.9 s, intersection: 1,619.5 s, low_speed: 3,598.6 s. Exact repeated scoreable inputs removed after hashing: 4.

The independent reference uses mapped painted lane boundaries and localized vehicle pose. It measures whether the pose origin is within 0.90 m of a marked boundary in a moving, non-intersection vehicle lane. The camera-only algorithm uses horizontal image distance. Occlusions, map staleness, the fixed crop and camera domain shift can contribute errors. A conservative negative-onset count excludes windows that start active, gaps, and returns from abstention. Negative alarm duration and active runs including carry-in are included to show that burden. Driver intent, tire crossings, legally justified maneuvers and fleet-level false alarm rates require additional evidence.

## Same-definition VIL100 replay

Historically withheld clips come from roads already in the VIL test set. After excluding one source-trim alias and one clip with repeated JPEG content, 46 additional clips remain. The original image-space definition and two policies are unchanged.

| Cohort | Clips | Scored s | Negative s | New onsets on negative frames | All unmatched episodes | Both policies' matched events |
|---|---:|---:|---:|---:|---:|---:|
| original | 20 | 60.0 | 36.0 | 5 → 0 | 9 → 3 | 4/6 → 4/6 |
| additional | 46 | 129.8 | 99.4 | 7 → 1 | 7 → 1 | 3/5 → 3/5 |
| combined | 66 | 189.8 | 135.4 | 12 → 1 | 16 → 4 | 7/11 → 7/11 |

## Reproduce

From modern_rebuild, install the front-camera, detector, datasets and warning-audit extras. The first command regenerates the AV2 report from the three checked-in compressed traces. The second rebuilds the extended VIL100 experiment from the original local assets and manifests.

```sh
python scripts/audit_av2_warnings.py
python scripts/expand_vil_warning_replay.py
```

To regenerate AV2 inputs and traces from the public bucket, run the following for each of val, train and test with a separate cache directory.

```sh
python scripts/fetch_av2_warning_samples.py /tmp/av2-val --split val --scorable-prefix
python scripts/audit_av2_warnings.py --cache /tmp/av2-val --partition val
```

Each trace includes original timestamps, input fingerprints for scored samples, exclusion reasons, reference labels, the two camera observations and transition times. Unscorable trailing frames do not require camera inference. The output summary contains the exclusions and both policies' metrics for every individual log. [Evaluation protocol](protocol.md) · [External results](av2-report.json) · [VIL100 results](vil-report.json)

Argoverse 2 Sensor Dataset, Wilson et al., NeurIPS Datasets and Benchmarks, 2021. The AV2-derived traces are adapted from public camera, map and pose data and provided under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). [Dataset and attribution](https://www.argoverse.org/av2.html) · [Official sensor and map guide](https://argoverse.github.io/user-guide/datasets/sensor.html). VIL100, Zhang et al., ICCV 2021. [Dataset paper](https://openaccess.thecvf.com/content/ICCV2021/papers/Zhang_VIL-100_A_New_Dataset_and_a_Baseline_Model_for_Video_ICCV_2021_paper.pdf).
