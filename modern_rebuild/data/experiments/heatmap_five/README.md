# Five heatmap improvement rounds

The baseline is the single-frame heatmap at threshold 0.5. Each challenger starts from the latest accepted checkpoint, uses AdamW with a learning rate of 0.00015, seed 41, and trains for four epochs on 5,495 frames. After each epoch, thresholds 0.05–0.95 (step 0.01) are scored on the same 582 validation windows. A challenger must improve precision without losing any correct reported anchors relative to the incumbent. The 3% image-width tolerance is constant.

| Round | Hypothesis | Parent | Candidate precision | Recall | Decision |
|---:|---|---|---:|---:|---|
| 1 | low-rate | lane_heatmap | 87.33% | 88.49% | Accept |
| 2 | unsupported-peaks | 1 | 87.28% | 88.50% | Reject |
| 3 | photometric | 1 | 91.93% | 88.73% | Accept |
| 4 | slope-consistency | 3 | 90.30% | 88.74% | Reject |
| 5 | narrow-location | 3 | 90.51% | 88.78% | Reject |

Round 3 is the selected single-frame checkpoint, with threshold 0.68. Its grayscale gain and offset augmentation follows the accepted low-rate fine-tuning. Each round includes additional optimization and threshold selection, so the comparison measures the resulting checkpoint and operating point together.

## Final paired evaluation

| Dataset | Model | Precision | Recall | F1 | Reports without reference |
|---|---|---:|---:|---:|---:|
| vil100 (1940 frames) | original | 51.66% | 76.39% | 61.64% | 13317 |
| vil100 (1940 frames) | selected | 62.43% | 77.93% | 69.32% | 7963 |
| tusimple (2718 frames) | original | 93.49% | 95.84% | 94.65% | 2222 |
| tusimple (2718 frames) | selected | 94.48% | 95.81% | 95.14% | 1776 |

The final pair was evaluated once after the five validation decisions. These test sets were used in earlier project benchmarks. Validation covers six clips from two roads; previously unobserved drives and departure-event labels remain outside this experiment. TuSimple recall decreased slightly, so the renderer's default stays on the original checkpoint. Use the selected checkpoint explicitly for comparison.

Run from modern_rebuild with the existing manifests and front-camera environment:

~~~bash
for round in 1 2 3 4 5; do python scripts/iterate_heatmap.py "$round" || break; done
python scripts/score_heatmap_iterations.py
python scripts/render_lane_heatmap.py ../legacy_rebuild/data/samples/udacity_solidWhiteRight.mp4 outputs/front_camera/heatmap/five_rounds_udacity.mp4 --weights data/experiments/heatmap_five/3.pt
~~~
