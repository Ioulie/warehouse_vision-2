#!/bin/bash
set -euo pipefail

cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate

python scripts/auto_label_anylogic.py \
  --input dataset/raw_frames \
  --output dataset/autolabeled \
  --class-name load_unit \
  --scene-x1 0.00 \
  --scene-y1 0.00 \
  --scene-x2 1.00 \
  --scene-y2 1.00 \
  --min-area 80 \
  --max-area-ratio 0.04 \
  --preview

python scripts/split_yolo_dataset.py \
  --input dataset/autolabeled \
  --output dataset/warehouse_yolo \
  --class-name load_unit \
  --train 0.8 \
  --val 0.15 \
  --test 0.05

python scripts/package_colab_dataset.py \
  --dataset dataset/warehouse_yolo \
  --notebook notebooks/train_yolo11_anylogic_colab.ipynb \
  --readme COLAB_TRAINING_README.md \
  --output output/colab/warehouse_yolo_colab_package.zip
