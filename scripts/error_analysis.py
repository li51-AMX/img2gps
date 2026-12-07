#!/usr/bin/env python3
"""
Error analysis of a trained run, to decide where to collect more data.

    python -I scripts/error_analysis.py --run C3_convnext_tiny            # val + test predictions
    python -I scripts/error_analysis.py --loco LOCO_c1 LOCO_clara LOCO_internal

For every evaluated image: error, distance from its capture point to the nearest *training* capture
point, collector, compass heading, the phone's GPS-accuracy estimate. Writes a summary table, an error
map and contact sheets of the worst / best predictions to experiments/analysis/<name>/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from PIL import Image, ImageDraw, ImageOps  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import DATA_DIR, haversine_m, local_xy_m  # noqa: E402

REF_LAT, REF_LON = 39.9518, -75.1915
EXP = ROOT / "experiments"


def load_eval(run: str, csv: str, pred_file: str) -> pd.DataFrame:
    df = pd.read_csv(DATA_DIR / csv)
    pred = np.load(EXP / run / pred_file)
    df["pred_lat"], df["pred_lon"] = pred[:, 0], pred[:, 1]
    df["err_m"] = haversine_m(df.Latitude.to_numpy(), df.Longitude.to_numpy(), pred[:, 0], pred[:, 1])
    df["run"] = run
    return df


def point_xy(df: pd.DataFrame) -> pd.DataFrame:
    g = df.groupby("group").agg(lat=("Latitude", "median"), lon=("Longitude", "median"))
    g["x"], g["y"] = local_xy_m(g.lat.to_numpy(), g.lon.to_numpy(), REF_LAT, REF_LON)
    return g


def add_coverage(ev: pd.DataFrame, train: pd.DataFrame) -> pd.DataFrame:
    tp, ep = point_xy(train), point_xy(ev)
    d = np.hypot(ep.x.to_numpy()[:, None] - tp.x.to_numpy()[None], ep.y.to_numpy()[:, None] - tp.y.to_numpy()[None])
    ep["nearest_train_m"] = d.min(1)
    ep["train_pts_within_20m"] = (d <= 20).sum(1)
    return ev.merge(ep[["x", "y", "nearest_train_m", "train_pts_within_20m"]], left_on="group", right_index=True)


def binned(ev: pd.DataFrame, col: str, bins, labels) -> pd.DataFrame:
    b = pd.cut(ev[col], bins=bins, labels=labels, right=False)
    t = ev.groupby(b, observed=True).err_m.agg(n="size", mean="mean", median="median")
    t["pct_over_25m"] = ev.groupby(b, observed=True).err_m.apply(lambda e: 100 * (e > 25).mean())
    return t.round(1)


def contact_sheet(rows: pd.DataFrame, path: Path, title: str, w: int = 180, h: int = 240, cols: int = 6) -> None:
    n = len(rows)
    nrows = (n + cols - 1) // cols
    sheet = Image.new("RGB", (cols * w, nrows * (h + 30) + 30), "white")
    d = ImageDraw.Draw(sheet)
    d.text((5, 8), title, fill="black")
    for k, (_, r) in enumerate(rows.iterrows()):
        with Image.open(DATA_DIR / r.file_name) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((w - 4, h - 4))
        x, y = (k % cols) * w, 30 + (k // cols) * (h + 30)
        sheet.paste(im, (x + 2, y))
        d.text((x + 3, y + h - 2), f"{r.err_m:.0f} m | {str(r.source)[:10]} | nn {r.nearest_train_m:.0f} m", fill="black")
    sheet.save(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", help="run trained on train.csv with val_pred.npy / test_pred.npy")
    ap.add_argument("--loco", nargs="+", help="leave-one-collector-out runs LOCO_<tag> (test_pred.npy)")
    args = ap.parse_args()

    if args.loco:
        name = "LOCO"
        parts = []
        for run in args.loco:
            tag = run.split("_", 1)[1]
            ev = load_eval(run, f"loco_{tag}_test.csv", "test_pred.npy")
            parts.append(add_coverage(ev, pd.read_csv(DATA_DIR / f"loco_{tag}_train.csv")))
        ev = pd.concat(parts, ignore_index=True)
        train = pd.read_csv(DATA_DIR / "all.csv").query("source != 'starter'")
    else:
        name = args.run
        train = pd.read_csv(DATA_DIR / "train.csv")
        ev = pd.concat([load_eval(args.run, "val.csv", "val_pred.npy"),
                        load_eval(args.run, "test.csv", "test_pred.npy")], ignore_index=True)
        ev = add_coverage(ev, train)

    out = EXP / "analysis" / name
    out.mkdir(parents=True, exist_ok=True)
    ev.to_csv(out / "per_image.csv", index=False)

    report = {"n": len(ev), "mean_m": round(ev.err_m.mean(), 1), "median_m": round(ev.err_m.median(), 1)}
    tables = {
        "by_nearest_train_point": binned(ev, "nearest_train_m", [0, 5, 10, 20, 40, 1e9],
                                         ["<5 m", "5-10 m", "10-20 m", "20-40 m", ">=40 m"]),
        "by_train_points_within_20m": binned(ev, "train_pts_within_20m", [0, 1, 3, 6, 1e9],
                                             ["0", "1-2", "3-5", ">=6"]),
        "by_collector": ev.groupby("source").err_m.agg(n="size", mean="mean", median="median").round(1),
        "by_heading": binned(ev.assign(h=(ev.heading_deg + 22.5) % 360), "h", list(range(0, 361, 45)),
                             ["N", "NE", "E", "SE", "S", "SW", "W", "NW"]),
        "by_phone_gps_error": binned(ev, "gps_error_m", [0, 5, 10, 15, 20, 1e9],
                                     ["<5", "5-10", "10-15", "15-20", ">=20"]),
    }
    lines = [f"# Error analysis: {name}", "", f"{report['n']} images, mean {report['mean_m']} m, "
             f"median {report['median_m']} m", ""]
    for k, t in tables.items():
        lines += [f"## {k}", "", t.to_markdown(), ""]
    # worst capture points
    pts = ev.groupby("group").agg(lat=("Latitude", "median"), lon=("Longitude", "median"), source=("source", "first"),
                                  n=("err_m", "size"), mean_err=("err_m", "mean"),
                                  nearest_train_m=("nearest_train_m", "first")).sort_values("mean_err", ascending=False)
    lines += ["## worst capture points", "", pts.head(15).round(5).to_markdown(), ""]
    (out / "report.md").write_text("\n".join(lines))
    print("\n".join(lines))

    # error map
    fig, ax = plt.subplots(figsize=(8, 8))
    tp = point_xy(train)
    ax.scatter(tp.x, tp.y, s=10, c="lightgray", label="training capture points")
    pe = ev.groupby("group").agg(x=("x", "first"), y=("y", "first"), e=("err_m", "mean"))
    sc = ax.scatter(pe.x, pe.y, c=pe.e.clip(upper=80), s=40, cmap="viridis_r", vmin=0, vmax=80,
                    edgecolors="black", linewidths=0.3, label="evaluated capture points")
    plt.colorbar(sc, ax=ax, label="mean error per capture point (m, capped at 80)")
    ax.set_aspect("equal")
    ax.set_xlabel("east of reference (m)")
    ax.set_ylabel("north of reference (m)")
    ax.set_title(f"{name}: where the model fails")
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "error_map.png", dpi=130)

    s = ev.sort_values("err_m")
    contact_sheet(s.tail(24).iloc[::-1], out / "worst.png", f"{name}: 24 worst predictions")
    contact_sheet(s.head(12), out / "best.png", f"{name}: 12 best predictions")
    json.dump(report, open(out / "summary.json", "w"))


if __name__ == "__main__":
    main()
