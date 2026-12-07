#!/bin/zsh
# Leave-one-collector-out: train on two collectors' photos, test on the third (C3 recipe, bf16).
cd "$(dirname "$0")/.."
for t in c1 clara internal; do
  .venv/bin/python -I train.py --name LOCO_${t} --arch convnext_tiny --train-csv loco_${t}_train.csv \
      --val-csv "" --test-csv loco_${t}_test.csv --epochs 20 --amp --workers 3 --no-save \
      --notes "leave-one-collector-out: held out ${t}"
done
