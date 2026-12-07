#!/bin/zsh
# ConvNeXt-T, C3 recipe + capture-point median labels (label denoising).
cd "$(dirname "$0")/.."
while kill -0 34208 2>/dev/null; do sleep 30; done   # wait for the DINOv2 runs (GPU)
.venv/bin/python -I train.py --name C6_convnext_tiny_pointmedian --arch convnext_tiny --train-csv train.csv \
    --val-csv val.csv --test-csv test.csv --epochs 20 --amp --workers 3 --point-median \
    --notes "C3 + capture-point median labels"
