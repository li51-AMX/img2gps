#!/usr/bin/env python3
"""
Leakage check: re-split the train+val pool *per image* (ignoring capture points), keeping the same
train/val sizes as the grouped split. Training the same recipe on both and comparing val error shows
how much a naive random split overstates accuracy (the ~8 views of a spot leak across the split).

Writes data/train_random.csv and data/val_random.csv.
"""

from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / "data"
tv = pd.read_csv(DATA / "trainval.csv")
n_val = int((tv["split"] == "val").sum())
idx = np.random.default_rng(5190).permutation(len(tv))
val = tv.iloc[idx[:n_val]].copy()
train = tv.iloc[idx[n_val:]].copy()
train.to_csv(DATA / "train_random.csv", index=False)
val.to_csv(DATA / "val_random.csv", index=False)
shared = len(set(train["group"]) & set(val["group"]))
print(f"random split: train {len(train)}, val {len(val)}; capture points present in both: {shared} "
      f"of {val['group'].nunique()} val capture points")
