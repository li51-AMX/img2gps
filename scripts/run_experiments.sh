#!/usr/bin/env bash
# Reproduce the basic-component experiments (run from the project root).
#   stage "ladder"   : references + one-change-at-a-time ablation on ResNet-18 (3 seeds each)
#   stage "backbone" : backbone comparison with the full recipe
#   stage <name> ... : any subset, e.g. `scripts/run_experiments.sh ladder`
set -euo pipefail
cd "$(dirname "$0")/.."
PY=".venv/bin/python -I"
export SSL_CERT_FILE="$(.venv/bin/python -c 'import certifi; print(certifi.where())')"
export PYTORCH_ENABLE_MPS_FALLBACK=1
SEEDS=${SEEDS:-"0 1 2"}

run() {  # run <name> <args...>   (skips runs that already finished)
  local name=$1; shift
  if [[ -f "experiments/$name/metrics.json" ]]; then echo "skip $name"; return; fi
  $PY train.py --name "$name" "$@" 2>&1 | grep -E "^\[|ep +[0-9]+/|TEST" || true
}

refs() {
  $PY evaluate.py --name R0_constant_mean --constant-mean data/train.csv --csv data/val.csv data/test.csv data/external.csv
  $PY evaluate.py --name R1_course_baseline_weights \
    --model "Proj A Template 2/tested baseline/model.py" \
    --preprocess "Proj A Template 2/tested baseline/preprocess.py" \
    --weights "Proj A Template 2/tested baseline/model.pth" --csv data/val.csv data/test.csv data/external.csv 2>&1 | grep -v Warn
}

ladder() {
  for s in $SEEDS; do
    # A1: course baseline recipe (sideways images, lat/lon std-normalised MSE, Adam 1e-3, StepLR, 2 epochs)
    run A1_baseline_recipe_s$s --preset baseline --seed $s --no-save
    # A2: + EXIF orientation applied (upright images)
    run A2_upright_s$s --preset baseline --exif-transpose --seed $s --no-save
    # A3: + training recipe: AdamW (backbone 3e-4, head x10), warmup+cosine, 15 epochs, dropout 0.1, grad clip
    run A3_recipe_s$s --arch resnet18 --target latlon_std --loss mse --aug none --epochs 15 --seed $s --no-save
    # A4: + metric target frame + Euclidean-distance loss (aligned with the Haversine metric)
    run A4_metric_dist_s$s --arch resnet18 --target metric --loss dist --aug none --epochs 15 --seed $s --no-save
    # A5: + light augmentation (aspect-aware random resized crop + colour jitter)
    run A5_aug_light_s$s --arch resnet18 --aug light --epochs 15 --seed $s --no-save
    # A6: + strong augmentation (+ small rotation, blur, grayscale, random erasing)
    run A6_aug_strong_s$s --arch resnet18 --aug strong --epochs 15 --seed $s --no-save
  done
}

backbone() {
  run C1_resnet50 --arch resnet50 --epochs 20 --seed 0
  run C2_efficientnet_b0 --arch efficientnet_b0 --epochs 20 --lr 1e-3 --seed 0
  run C3_convnext_tiny --arch convnext_tiny --epochs 20 --seed 0
  run C4_efficientnet_v2_s --arch efficientnet_v2_s --epochs 20 --lr 1e-3 --seed 0
  run C5_swin_t --arch swin_t --epochs 20 --lr 2e-4 --seed 0
}

leakage() {  # same recipe, grouped vs per-image random split of the same train+val pool
  $PY scripts/make_random_split.py
  # compare against A6_aug_strong_s0 (identical recipe on the grouped split)
  run L2_random_split --arch resnet18 --aug strong --epochs 15 --seed 0 --no-save \
    --train-csv train_random.csv --val-csv val_random.csv
}

stages=${*:-"refs ladder backbone leakage"}
for st in $stages; do echo "=== $st ==="; $st; done
