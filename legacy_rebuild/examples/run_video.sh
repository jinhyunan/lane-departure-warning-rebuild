#!/usr/bin/env bash
set -euo pipefail

python -m ldw_rebuild.cli video \
  data/samples/synthetic_straight.mp4 \
  --out outputs/synthetic_straight_annotated.mp4 \
  --metrics outputs/synthetic_straight_metrics.csv

