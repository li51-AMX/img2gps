#!/usr/bin/env python3
"""
Merge the imported Hugging Face datasets (data/hf_meta/*.csv, from import_hf.py) into one extra training
table, data/ext_hf.csv.

  1. keep rows with finite coordinates inside the test region (same box as clean_and_split.py);
  2. drop duplicates: many repositories re-upload other cohorts' photos, so two images are the same photo
     if their 64-bit dHashes differ in <= --max-hamming bits and their labels are <= --max-dist-m apart.
     The first copy is kept, in the order the datasets are listed in PRIORITY (then alphabetically);
  3. check that none of our own photos (val/test in particular) appear in the external data.

Writes data/ext_hf.csv (training-table columns + dataset/orig metadata) and data/ext_hf_summary.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from common import local_xy_m  # noqa: E402
from clean_and_split import REGION  # noqa: E402

DATA = ROOT / "data"
REF_LAT, REF_LON = 39.9518, -75.1915  # same reference point as submission/model.py
PRIORITY = [  # cleaner / larger originals first, so re-uploads are the ones dropped
    "hf:maxstiles/Img2GPS",
    "hf:tianyi-in-the-bush/penncampus_image2gps_larger_merged_cleaned",
]


HOLDOUT = ["hf:darrentweng/penn-image2gps", "hf:Wu52F/Image2GPS_dataset"]


def popcount64(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1)


def hash_ints(hexes) -> np.ndarray:
    return np.array([int(h, 16) for h in hexes], dtype=np.uint64)


def dedupe(df: pd.DataFrame, max_ham: int, max_dist: float) -> np.ndarray:
    """Boolean keep-mask; df is already in priority order."""
    h = hash_ints(df["dhash"])
    x, y = df["x_m"].to_numpy(), df["y_m"].to_numpy()
    cell = max_dist
    cx, cy = np.floor(x / cell).astype(int), np.floor(y / cell).astype(int)
    keep = np.ones(len(df), bool)
    kept_by_cell: dict = {}
    for i in range(len(df)):
        cand = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cand += kept_by_cell.get((cx[i] + dx, cy[i] + dy), [])
        if cand:
            c = np.array(cand)
            near = np.hypot(x[c] - x[i], y[c] - y[i]) <= max_dist
            if near.any() and (popcount64(h[c[near]] ^ h[i]) <= max_ham).any():
                keep[i] = False
                continue
        kept_by_cell.setdefault((cx[i], cy[i]), []).append(i)
    return keep


def own_hashes() -> pd.DataFrame:
    from PIL import ImageOps

    from import_hf import dhash  # noqa: E402

    own = pd.read_csv(DATA / "all.csv")
    hs = []
    for f in own["file_name"]:
        with Image.open(DATA / f) as im:
            im.draft("RGB", (512, 512))
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((512, 512))
            hs.append(dhash(im))
    own["dhash"] = hs
    return own


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-hamming", type=int, default=4)
    ap.add_argument("--max-dist-m", type=float, default=25.0)
    args = ap.parse_args()

    metas = sorted((DATA / "hf_meta").glob("*.csv"))
    df = pd.concat([pd.read_csv(m) for m in metas], ignore_index=True)
    n0 = len(df)
    stats = {"raw": df.groupby("source").size().to_dict()}

    ok = np.isfinite(df["Latitude"]) & np.isfinite(df["Longitude"])
    ok &= df["Latitude"].between(REGION["lat_min"], REGION["lat_max"])
    ok &= df["Longitude"].between(REGION["lon_min"], REGION["lon_max"])
    stats["outside_region"] = df[~ok].groupby("source").size().to_dict()
    df = df[ok].copy()

    # The spec asks for upright (portrait) phone photos and the test set follows it. Landscape images
    # after EXIF transposition are mostly sideways photos whose orientation tag was stripped on upload.
    rot = df["exif_orient"].isin([5, 6, 7, 8])
    w = np.where(rot, df["orig_h"], df["orig_w"])
    h = np.where(rot, df["orig_w"], df["orig_h"])
    landscape = w > 1.05 * h
    # tianyi-in-the-bush/..._merged_cleaned is mostly 720x720 video frames (often the walker's face,
    # ~17 frames per label); keep only its regular photos.
    video = (df["source"] == "hf:tianyi-in-the-bush/penncampus_image2gps_larger_merged_cleaned") & (w == h)
    stats["landscape"] = df[landscape].groupby("source").size().to_dict()
    stats["video_frames"] = df[video & ~landscape].groupby("source").size().to_dict()
    df = df[~landscape & ~video].copy()

    rank = {s: i for i, s in enumerate(PRIORITY)}
    df["_rank"] = df["source"].map(lambda s: rank.get(s, len(PRIORITY)))
    df = df.sort_values(["_rank", "source", "file_name"], kind="stable").reset_index(drop=True)
    x, y = local_xy_m(df["Latitude"].to_numpy(), df["Longitude"].to_numpy(), REF_LAT, REF_LON)
    df["x_m"], df["y_m"] = x, y
    keep = dedupe(df, args.max_hamming, args.max_dist_m)
    stats["duplicates"] = df[~keep].groupby("source").size().to_dict()
    df = df[keep].copy()

    # our own photos must not be in the external pool
    own = own_hashes()
    ox, oy = local_xy_m(own["Latitude"].to_numpy(), own["Longitude"].to_numpy(), REF_LAT, REF_LON)
    oh = hash_ints(own["dhash"])
    eh = hash_ints(df["dhash"])
    ex, ey = df["x_m"].to_numpy(), df["y_m"].to_numpy()
    overlap = 0
    for i in range(len(own)):
        near = np.hypot(ex - ox[i], ey - oy[i]) <= args.max_dist_m
        if near.any() and (popcount64(eh[near] ^ oh[i]) <= args.max_hamming).any():
            overlap += 1
    stats["own_photos_found_in_external"] = overlap

    df["group"] = -1
    df["split"] = "ext"
    cols = ["file_name", "Latitude", "Longitude", "source", "group", "split", "src_split", "orig_w", "orig_h",
            "exif_orient", "dhash"]
    df[cols].to_csv(DATA / "ext_hf.csv", index=False)
    # Two whole collections from other collectors (no duplicates elsewhere) are held out as a
    # "new photographer / new season" check set; the final model trains on everything.
    hold = df["source"].isin(HOLDOUT)
    df.loc[~hold, cols].to_csv(DATA / "ext_train.csv", index=False)
    df.loc[hold, cols].assign(split="ext_val").to_csv(DATA / "ext_val.csv", index=False)
    stats["ext_val_sources"] = {s: int((df["source"] == s).sum()) for s in HOLDOUT}
    stats["kept"] = df.groupby("source").size().to_dict()
    stats["totals"] = {"raw": n0, "kept": int(len(df))}
    (DATA / "ext_hf_summary.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats["totals"]), "own photos found in external:", overlap)
    print(pd.DataFrame({k: pd.Series(v) for k, v in stats.items() if isinstance(v, dict) and k not in ("totals", "ext_val_sources")})
          .fillna(0).astype(int).sort_values("raw", ascending=False).to_string())


if __name__ == "__main__":
    main()
