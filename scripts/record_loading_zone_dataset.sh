#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate

python scripts/capture_dataset_frames.py \
  --source window \
  --output dataset/raw_frames \
  --frames 650 \
  --interval 0.12 \
  --resize-width 1280 \
  --crop-percent 0.03,0.10,0.97,0.75 \
  --prefix loading_zone \
  --keyword "Distribution Center" \
  --keyword "Simulation - AnyLogic"
