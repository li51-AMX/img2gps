#!/bin/zsh
cd "$(dirname "$0")/.."
while kill -0 98119 2>/dev/null; do sleep 30; done   # wait for C6
.venv/bin/python -I train.py --name D_dinov2_lr3e-4 --arch dinov2_vits14 --train-csv train.csv \
    --val-csv val.csv --test-csv test.csv --epochs 20 --lr 3e-4 --llrd 0.85 --drop-path 0.1 \
    --amp --workers 3 --notes "DINOv2 ViT-S/14, llrd 0.85, drop path 0.1"
