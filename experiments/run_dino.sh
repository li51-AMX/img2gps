#!/bin/zsh
# DINOv2 ViT-S/14 fine-tuning on the train split (val for selection, test reported), two learning rates.
cd "$(dirname "$0")/.."
while kill -0 6822 2>/dev/null; do sleep 30; done   # wait for the LOCO runs (GPU)
for lr in 5e-5 1e-4; do
  .venv/bin/python -I train.py --name D_dinov2_lr${lr} --arch dinov2_vits14 --train-csv train.csv \
      --val-csv val.csv --test-csv test.csv --epochs 20 --lr ${lr} --llrd 0.75 --drop-path 0.1 \
      --amp --workers 3 --notes "DINOv2 ViT-S/14, llrd 0.75, drop path 0.1"
done
