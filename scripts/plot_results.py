#!/usr/bin/env python3
"""
Report figures from the experiment outputs (static PNGs, light theme).

  ablation.png   val mean distance per configuration (mean +- std over seeds) with reference lines
  curves.png     val mean distance per epoch for selected runs
  error_cdf.png  cumulative distribution of per-image errors on a split for selected models
  error_map.png  per-image errors of one model on a map (truth -> prediction)

Usage:
  python -I scripts/plot_results.py --curves A1_baseline_recipe_s0 A6_aug_strong_s0 C3_convnext_tiny \
      --cdf R0_constant_mean R1_course_baseline_weights A1_baseline_recipe_s0 F1_final_trainonly \
      --map F1_final_trainonly --split test
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import haversine_m  # noqa: E402

EXP = ROOT / "experiments"
OUT = EXP / "figures"

# Reference palette (validated: scripts/validate_palette.js, light mode) -- fixed slot order.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600"]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ_BLUE = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]

plt.rcParams.update({
    "font.size": 9, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
    "ytick.color": INK2, "axes.titlecolor": INK, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "legend.labelcolor": INK2,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 200,
})


DISPLAY = {
    "R0_constant_mean": "constant mean",
    "R1_course_baseline_weights": "course baseline weights",
    "T1_baseline_recipe": "baseline recipe, retrained",
    "A1_baseline_recipe": "baseline recipe, retrained",
    "A6_aug_strong": "ResNet-18, full recipe",
    "C3_convnext_tiny": "ConvNeXt-Tiny (ours)",
    "C4_efficientnet_v2_s": "EfficientNet-V2-S",
    "E1_ens_convnext_effv2s": "ensemble ConvNeXt-T + EffNet-V2-S",
}


def short(name: str) -> str:
    return re.sub(r"_s\d+$", "", name)


def display(name: str) -> str:
    return DISPLAY.get(short(name), short(name))


def ablation_plot() -> None:
    res = pd.read_csv(EXP / "results.csv")
    res = res[~res["name"].str.startswith("_")].drop_duplicates("name", keep="last")
    res = res[res["train"] == "train.csv"]
    res["config"] = res["name"].map(short)
    agg = res.groupby("config", sort=False)["val_mean_m"].agg(["mean", "std", "count"]).reset_index()
    agg = agg[agg["config"].str.match(r"^[AC]\d")]
    if agg.empty:
        return
    refs = {}
    ref_path = EXP / "eval_results.jsonl"
    if ref_path.exists():
        for line in ref_path.read_text().splitlines():
            r = json.loads(line)
            if "val" not in r:
                continue
            if r["name"].startswith("R"):
                refs[r["name"]] = r["val"]["mean_m"]
            elif r["name"].startswith("E"):  # ensembles: one bar each
                agg = pd.concat([agg, pd.DataFrame([{"config": r["name"], "mean": r["val"]["mean_m"],
                                                     "std": np.nan, "count": 1}])], ignore_index=True)

    fig, ax = plt.subplots(figsize=(7, 0.42 * len(agg) + 1.6))
    ax.set_axisbelow(True)
    y = np.arange(len(agg))[::-1]
    ax.barh(y, agg["mean"], height=0.6, color=SERIES[0], xerr=agg["std"].fillna(0),
            error_kw={"ecolor": INK2, "elinewidth": 1, "capsize": 2})
    for yi, (m, s, n) in zip(y, agg[["mean", "std", "count"]].itertuples(index=False)):
        label = f"{m:.1f}" + (f" ± {s:.1f}" if n > 1 else "")
        ax.text(m + (0 if np.isnan(s) else s) + 1.5, yi, label, va="center", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels(agg["config"], color=INK)
    ax.grid(axis="y", visible=False)
    for i, (name, val) in enumerate(refs.items()):
        ax.axvline(val, color=INK2, lw=1, ls=(0, (4, 3)))
        ax.text(val - 1, -0.55 + 0.5 * i, f"{display(name)}\n{val:.1f} m", fontsize=7.5, color=INK2, ha="right",
                va="bottom")
    ax.set_xlabel("validation mean Haversine distance (m)  — lower is better")
    ax.set_title("Ablation ladder and backbone comparison (val, grouped split)", loc="left")
    ax.set_xlim(0, max(list(refs.values()) + list(agg["mean"] + agg["std"].fillna(0))) * 1.12)
    ax.set_ylim(-0.7, len(agg) - 0.3)
    fig.tight_layout()
    fig.savefig(OUT / "ablation.png")
    plt.close(fig)


def curves_plot(names) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ends = []
    for i, name in enumerate(names[:4]):
        hist = json.loads((EXP / name / "history.json").read_text())
        ep = [h["epoch"] for h in hist]
        val = [h["val_mean_m"] for h in hist]
        ax.plot(ep, val, color=SERIES[i], lw=2, label=display(name))
        ends.append([ep[-1], val[-1], f"{display(name)} {val[-1]:.1f} m"])
    lo, hi = ax.get_ylim()
    gap = 0.055 * (hi - lo)  # push overlapping end labels apart vertically
    ends.sort(key=lambda e: e[1])
    for a, b in zip(ends, ends[1:]):
        if abs(a[0] - b[0]) < 3 and b[1] - a[1] < gap:
            b[1] = a[1] + gap
    for x, yv, text in ends:
        ax.text(x + 0.3, yv, text, color=INK, fontsize=7.5, va="center")
    ax.set_xlabel("epoch")
    ax.set_ylabel("val mean distance (m)")
    ax.set_title("Validation error during training", loc="left")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_xlim(right=ax.get_xlim()[1] + 6)
    fig.tight_layout()
    fig.savefig(OUT / "curves.png")
    plt.close(fig)


def load_errors(name: str, split: str):
    true = pd.read_csv(ROOT / "data" / f"{split}.csv")[["Latitude", "Longitude"]].to_numpy()
    pred = np.load(EXP / name / f"{split}_pred.npy")
    return true, pred, haversine_m(true[:, 0], true[:, 1], pred[:, 0], pred[:, 1])


def cdf_plot(names, split: str) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for i, name in enumerate(names[:4]):
        _, _, d = load_errors(name, split)
        xs = np.sort(d)
        ys = np.arange(1, len(xs) + 1) / len(xs)
        ax.plot(xs, ys, color=SERIES[i], lw=2, label=f"{display(name)} (mean {d.mean():.1f} m)")
        level = [0.3, 0.45, 0.6, 0.75][i]  # one height per series so direct labels never collide
        k = min(np.searchsorted(ys, level), len(xs) - 1)
        ax.text(xs[k] + 3, ys[k], display(name), color=INK, fontsize=7.5, va="center")
    for t in (10, 25, 50):
        ax.axvline(t, color=AXIS, lw=0.8, ls=(0, (2, 2)))
    ax.set_xlabel(f"{split} error (m)")
    ax.set_ylabel("fraction of images ≤ error")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, None)
    ax.set_title(f"Cumulative error distribution ({split} split)", loc="left")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "error_cdf.png")
    plt.close(fig)


def map_plot(name: str, split: str) -> None:
    true, pred, d = load_errors(name, split)
    allc = pd.read_csv(ROOT / "data" / "all.csv")
    cmap = LinearSegmentedColormap.from_list("seq_blue", SEQ_BLUE[1:])
    fig, ax = plt.subplots(figsize=(6.5, 6.5))
    ax.scatter(allc["Longitude"], allc["Latitude"], s=4, c=GRID, label="all labelled photos", zorder=1)
    for (tl, tn), (pl, pn) in zip(true, pred):
        ax.plot([tn, pn], [tl, pl], color=AXIS, lw=0.6, zorder=2)
    sc = ax.scatter(true[:, 1], true[:, 0], c=d, cmap=cmap, s=16, vmin=0, vmax=np.percentile(d, 95),
                    edgecolors="white", linewidths=0.5, zorder=3)
    cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.02)
    cb.set_label("error (m)", color=INK2)
    cb.outline.set_visible(False)
    ax.set_aspect(1 / np.cos(np.radians(true[:, 0].mean())))
    ax.ticklabel_format(useOffset=False)
    ax.set_xlabel("longitude")
    ax.set_ylabel("latitude")
    ax.set_title(f"{display(name)}: {split} errors\n(dot = true location, grey line → prediction)", loc="left")
    ax.legend(loc="lower left", fontsize=8, markerscale=2)
    fig.tight_layout()
    fig.savefig(OUT / "error_map.png")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--curves", nargs="*", default=[])
    ap.add_argument("--cdf", nargs="*", default=[])
    ap.add_argument("--map", default=None)
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    ablation_plot()
    if args.curves:
        curves_plot(args.curves)
    if args.cdf:
        cdf_plot(args.cdf, args.split)
    if args.map:
        map_plot(args.map, args.split)
    print(f"figures in {OUT}")


if __name__ == "__main__":
    main()
