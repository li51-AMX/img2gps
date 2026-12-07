#!/usr/bin/env python3
"""
Step 2 of the data pipeline: clean ``data/raw_metadata.csv`` and make leakage-free splits.

Cleaning rules (first failing rule is recorded as ``drop_reason``):
  1. unreadable        -- file could not be decoded
  2. no_gps            -- no GPS EXIF
  3. duplicate         -- identical bytes (md5) to an earlier file
  4. outside_region    -- outside the test region (33rd-34th St x Walnut-Spruce St) plus a margin
  5. gps_error         -- iPhone-reported horizontal GPS error above --max-gps-error metres

Splitting: photos are grouped into *capture points* (the collection protocol takes ~8 photos while
rotating at one spot). A new capture point starts when the time gap to the previous photo of the same
collector exceeds --gap-s seconds (default 6 s: shots within a spot are 1-4 s apart, walking to the
next spot takes >= 8 s). GPS is deliberately not used: while standing still the iPhone position jitters
by 10-30 m, which split single spots in two and leaked views across the split. (--gap-m can add a
distance criterion; disabled by default.) Merging two adjacent spots is harmless (slightly more
conservative); splitting one spot is what causes leakage. Whole capture points are assigned to train/val/test (stratified per collector), so the
8 views of one spot never sit on both sides of a split. A random per-image split would leak
near-duplicate views and overstate accuracy.

Outputs (in --data):
  metadata_clean.csv            every kept image with group id + split
  train.csv / val.csv / test.csv / trainval.csv / all.csv   (file_name, Latitude, Longitude, ...)
  dropped.csv                   removed images and the reason
  dataset_summary.json          counts per source/split, GPS error stats, ...
  figures/map_splits.png, figures/gps_error_hist.png, figures/heading_hist.png
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import haversine_m, local_xy_m  # noqa: E402

# Generous bounding box around the 33rd-34th St / Walnut-Spruce St region (~60 m margin).
REGION = {"lat_min": 39.9494, "lat_max": 39.9541, "lon_min": -75.1945, "lon_max": -75.1883}
# Course starter photos (staff, 2024, iPhone 13): a different photographer/device/season, i.e. the only
# sample of the hidden-test distribution we have. Kept out of train/val/test as an external check set
# (external.csv); they are included in all.csv for the final model.
EXTERNAL_SOURCES = {"starter"}


def assign_groups(df: pd.DataFrame, gap_s: float, gap_m: float) -> pd.Series:
    order = df.sort_values(["source", "ts", "image_path"]).index
    group = pd.Series(-1, index=df.index, dtype=int)
    gid = -1
    prev_src, prev_ts, anchor = None, None, None
    for idx in order:
        r = df.loc[idx]
        new = (
            prev_src != r["source"]
            or pd.isna(r["ts"]) or prev_ts is None or pd.isna(prev_ts)
            or (r["ts"] - prev_ts).total_seconds() > gap_s
            or haversine_m(anchor[0], anchor[1], r["lat"], r["lon"]) > gap_m
        )
        if new:
            gid += 1
            anchor = (r["lat"], r["lon"])
        group[idx] = gid
        prev_src, prev_ts = r["source"], r["ts"]
    return group


def split_groups(df: pd.DataFrame, fractions: dict, seed: int) -> pd.Series:
    """Greedy stratified group split: per source, shuffle groups and give each to the split that is
    furthest below its target share of images."""
    rng = np.random.default_rng(seed)
    split = pd.Series("", index=df.index, dtype=object)
    names = list(fractions)
    for source, sdf in df.groupby("source"):
        if source in EXTERNAL_SOURCES:
            split[sdf.index] = "external"
            continue
        sizes = sdf.groupby("group").size()
        groups = sizes.index.to_numpy().copy()
        rng.shuffle(groups)
        filled = {k: 0 for k in names}
        total = sizes.sum()
        for g in groups:
            deficit = {k: fractions[k] * total - filled[k] for k in names}
            k = max(names, key=lambda n: deficit[n])
            filled[k] += sizes[g]
            split[sdf.index[sdf["group"] == g]] = k
    return split


def save_figures(df: pd.DataFrame, dropped: pd.DataFrame, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    ref_lat = df["lat"].mean()
    fig, ax = plt.subplots(figsize=(8, 8))
    colors = {"train": "#1f77b4", "val": "#ff7f0e", "test": "#2ca02c", "external": "#9467bd"}
    for s, c in colors.items():
        d = df[df["split"] == s]
        ax.scatter(d["lon"], d["lat"], s=10, c=c, label=f"{s} ({len(d)})", alpha=0.6)
    reg = dropped[dropped["drop_reason"].isin(["outside_region", "gps_error"])]
    if len(reg):
        ax.scatter(reg["lon"], reg["lat"], s=18, c="red", marker="x", label=f"dropped ({len(reg)})")
    r = REGION
    ax.plot([r["lon_min"], r["lon_max"], r["lon_max"], r["lon_min"], r["lon_min"]],
            [r["lat_min"], r["lat_min"], r["lat_max"], r["lat_max"], r["lat_min"]], "k--", lw=0.8,
            label="region bbox")
    ax.set_aspect(1 / np.cos(np.radians(ref_lat)))
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title("Image GPS locations by split (capture-point grouped)")
    ax.legend(loc="best", fontsize=8)
    ax.ticklabel_format(useOffset=False)
    fig.tight_layout()
    fig.savefig(out / "map_splits.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    for src, d in df.groupby("source"):
        ax.hist(d["gps_error_m"].dropna(), bins=30, alpha=0.5, label=src)
    ax.set_xlabel("iPhone GPS horizontal error estimate (m)")
    ax.set_ylabel("# images")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "gps_error_hist.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.hist(df["heading_deg"].dropna(), bins=36, color="#555")
    ax.set_xlabel("camera compass heading (deg)")
    ax.set_ylabel("# images")
    fig.tight_layout()
    fig.savefig(out / "heading_hist.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--max-gps-error", type=float, default=50.0)
    ap.add_argument("--gap-s", type=float, default=6.0)
    ap.add_argument("--gap-m", type=float, default=float("inf"))
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--test", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=5190)
    args = ap.parse_args()

    data = Path(args.data)
    df = pd.read_csv(data / "raw_metadata.csv")
    df["ts"] = pd.to_datetime(df["datetime"].astype(str).str.slice(0, 19), errors="coerce")

    reason = pd.Series("", index=df.index, dtype=object)
    reason[~df["readable"].astype(bool)] = "unreadable"
    reason[(reason == "") & (df["lat"].isna() | df["lon"].isna())] = "no_gps"
    dup = df.duplicated("md5", keep="first") & df["md5"].notna()
    reason[(reason == "") & dup] = "duplicate"
    r = REGION
    outside = ~(df["lat"].between(r["lat_min"], r["lat_max"]) & df["lon"].between(r["lon_min"], r["lon_max"]))
    reason[(reason == "") & outside] = "outside_region"
    bad_err = df["gps_error_m"].fillna(0) > args.max_gps_error
    reason[(reason == "") & bad_err] = "gps_error"
    df["drop_reason"] = reason

    kept = df[reason == ""].copy()
    dropped = df[reason != ""].copy()

    kept["group"] = assign_groups(kept, args.gap_s, args.gap_m)
    fractions = {"train": 1 - args.val - args.test, "val": args.val, "test": args.test}
    kept["split"] = split_groups(kept, fractions, args.seed)

    ref_lat, ref_lon = kept["lat"].mean(), kept["lon"].mean()
    kept["x_m"], kept["y_m"] = local_xy_m(kept["lat"], kept["lon"], ref_lat, ref_lon)

    kept = kept.sort_values(["split", "source", "ts", "image_path"])
    kept.to_csv(data / "metadata_clean.csv", index=False)
    dropped.to_csv(data / "dropped.csv", index=False)

    cols = {"image_path": "file_name", "lat": "Latitude", "lon": "Longitude"}
    extra = ["source", "group", "split", "heading_deg", "gps_error_m", "datetime"]

    def write(name: str, part: pd.DataFrame) -> None:
        part.rename(columns=cols)[list(cols.values()) + extra].to_csv(data / f"{name}.csv", index=False)

    for s in ("train", "val", "test", "external"):
        write(s, kept[kept["split"] == s])
    write("trainval", kept[kept["split"].isin(["train", "val"])])
    write("all", kept)

    # summary
    def per(col):
        return {str(k): int(v) for k, v in kept.groupby(col).size().items()}

    summary = {
        "raw_images": int(len(df)),
        "kept_images": int(len(kept)),
        "dropped": {str(k): int(v) for k, v in dropped["drop_reason"].value_counts().items()},
        "capture_points": int(kept["group"].nunique()),
        "images_per_capture_point": float(kept.groupby("group").size().mean()),
        "per_split": per("split"),
        "capture_points_per_split": {s: int(kept.loc[kept["split"] == s, "group"].nunique())
                                     for s in ("train", "val", "test", "external")},
        "per_source": per("source"),
        "per_source_split": {f"{a}/{b}": int(v) for (a, b), v in kept.groupby(["source", "split"]).size().items()},
        "gps_error_m": kept["gps_error_m"].describe().round(2).to_dict(),
        "lat_range": [float(kept["lat"].min()), float(kept["lat"].max())],
        "lon_range": [float(kept["lon"].min()), float(kept["lon"].max())],
        "extent_m": {"east_west": float(kept["x_m"].max() - kept["x_m"].min()),
                     "north_south": float(kept["y_m"].max() - kept["y_m"].min())},
        "mean_latlon": [float(ref_lat), float(ref_lon)],
        "std_latlon": [float(kept["lat"].std(ddof=0)), float(kept["lon"].std(ddof=0))],
        "date_range": [str(kept["ts"].min()), str(kept["ts"].max())],
        "capture_dates": per(kept["ts"].dt.date.astype(str)),
        "devices": per("device"),
        "settings": vars(args),
        "region_bbox": REGION,
    }
    (data / "dataset_summary.json").write_text(json.dumps(summary, indent=2))
    save_figures(kept, dropped, data / "figures")
    print(json.dumps({k: summary[k] for k in ("raw_images", "kept_images", "dropped", "capture_points",
                                               "images_per_capture_point", "per_split",
                                               "capture_points_per_split", "per_source", "extent_m",
                                               "capture_dates")}, indent=2))


if __name__ == "__main__":
    main()
