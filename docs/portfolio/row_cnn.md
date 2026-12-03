# Learning lane position from image strips

The CNN reads an 11-row grayscale strip at each of the profile's three anchor heights. A shared convolutional filter scores each horizontal position. Mirroring the right-side window lets both sides use the same filters. A side is returned when all three anchor scores reach 0.5. The scores are uncalibrated. The existing comparison pipeline decides whether to use the prediction.

## Results

Both models trained on the same ten synthetic clips, one per case. Evaluation used the second clip from each case, with duplicate golden frame indices counted once. The affine baseline was refitted with its existing training procedure. Synthetic training and evaluation share the same renderer. A strict pass requires all three horizontal positions on one side to satisfy the profile tolerance. The source profiles provide the reference coordinates.

| Evaluation set | Unique frames | Visible sides | Affine strict passes | CNN strict passes |
| --- | ---: | ---: | ---: | ---: |
| Ten held-out synthetic clips | 80 | 154 | 115 (74.7%) | 154 (100%) |
| Udacity solidWhiteRight | 9 | 18 | 0 | 1 (5.6%) |

Both models correctly withheld predictions on six unrendered synthetic sides. On solidWhiteRight the CNN returned 13 geometrically incorrect sides and withheld four. The two other road clips have no golden frames. Across all three full videos the hybrid accepted the CNN on 0/221 solidWhiteRight, 0/681 solidYellowLeft and 0/251 challenge frames. These results measure lane localization and gate behavior. Departure-event recall and false-warning rates require event labels.

[Per-clip counts and training split](row_cnn_metrics.json) · [Road video sources and download commands](real_road_comparison_evidence.md)

## Reproduce

Run from `modern_rebuild` in a Python 3.12 virtual environment. The measured run used torch 2.15.0, OpenCV 5.1.0 and NumPy 2.5.5 on CPU. For the full report, download the two optional road clips using the linked source instructions.

~~~bash
pip install -e '.[cnn,detector,dev]'
python scripts/generate_synthetic_benchmark.py --profiles-dir .venv/generated-row-benchmark/profiles \
  --manifest .venv/generated-row-benchmark/manifest.csv
python scripts/train_row_cnn.py --report outputs/row_cnn_metrics.json \
  --real-video ../legacy_rebuild/data/samples/udacity_solidWhiteRight.mp4 \
  --real-video ../legacy_rebuild/data/samples/udacity_solidYellowLeft.mp4 \
  --real-video ../legacy_rebuild/data/samples/udacity_challenge.mp4
python scripts/generate_comparison_video.py \
  --input ../legacy_rebuild/data/samples/udacity_solidWhiteRight.mp4 \
  --profile data/profiles/udacity_solidWhiteRight.json \
  --ml-model data/models/row_cnn.pt \
  --out outputs/row_cnn_solidWhiteRight.mp4 --metrics outputs/row_cnn_solidWhiteRight.csv
~~~

The comparison command can also run directly with the included checkpoint. Its fourth panel shows the hybrid decision. The CSV records whether the CNN was used and accepted on each frame.

## Real-road fine-tuning on TuSimple

We fine-tuned the synthetic checkpoint on 256 labeled highway frames (1,474 usable anchor strips) and compared both checkpoints on 64 different clips drawn from TuSimple's test annotations. The downloader selects one image per clip by a stable hash from the images available on the pinned mirror. This pilot samples part of the collection.

| Test set | Synthetic checkpoint | TuSimple fine-tuned checkpoint |
| --- | ---: | ---: |
| TuSimple pilot, three anchors within 38.4 px | 40/116 (34.5%) | 55/116 (47.4%) |
| Udacity solidWhiteRight, profile strict pass | 1/18 | 1/18 |

Ego boundaries are inferred from the closest labeled lines on either side of the image center at 82% image height. Coordinates are interpolated only between adjacent valid labels. Of 128 possible test sides, 12 lacked a complete reference at the selected anchors. The denominator includes model misses. This project-specific measure covers lane geometry. The official TuSimple metric and departure-event accuracy were not evaluated.

From the environment above, run the following commands. The fine-tuned checkpoint works with the same comparison CLI via `--ml-model data/models/row_cnn_tusimple.pt`.

~~~bash
python scripts/prepare_tusimple_pilot.py
python scripts/train_tusimple_pilot.py --report outputs/tusimple_pilot.json
~~~

[Annotation format](https://github.com/TuSimple/tusimple-benchmark/blob/master/doc/lane_detection/readme.md) · [Official download notice](https://github.com/TuSimple/tusimple-benchmark/issues/3) · [Pinned data mirror](https://huggingface.co/datasets/dotblue/TuSimple/tree/3ab1eb751e3036a83b1e40c33a1da7e77b240c84) · [Counts](tusimple_pilot.json)
