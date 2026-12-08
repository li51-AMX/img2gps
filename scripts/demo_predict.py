#!/usr/bin/env python3
"""
Show the submission model predicting a few photos it has never seen (for the video and the report).

Loads a submission package exactly as the leaderboard does (its preprocess.prepare_data, then
Model().predict), picks one random photo from each of --n random capture points, prints the prediction,
the error and the gallery photos the model matched, and draws a figure: each query next to its best
match, and a map of true (blue) and predicted (orange) positions over the gallery photos (grey).

Default: the leaderboard package submission_ensemble_dec5 (gallery = 1,751 photos up to 5 Dec) on the
photos of 6 Dec, which are not in its gallery. Truth = audited labels (data/all_supp2_repaired.csv).

    .venv/bin/python -I scripts/demo_predict.py
    .venv/bin/python -I scripts/demo_predict.py --n 4 --seed 1 --rotate 90

--rotate turns the query pixels (and drops EXIF) before the model sees them, to show the orientation fix.
Writes experiments/demo/<package>_<source>_seed<seed>.{csv,png}.
"""
from __future__ import annotations

import argparse
import importlib
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
GALLERY_CSV = {1751: "all_supp_repaired.csv", 2454: "all_supp2_repaired.csv"}


def haversine_m(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.radians(a), np.radians(b)
    h = np.sin((b[:, 0] - a[:, 0]) / 2) ** 2 + np.cos(a[:, 0]) * np.cos(b[:, 0]) * np.sin((b[:, 1] - a[:, 1]) / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(h))


def upright(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--package", default="submission_ensemble_dec5")
    ap.add_argument("--csv", default="data/all_supp2_repaired.csv", help="photos + labels (file_name relative to data/)")
    ap.add_argument("--source", default="supplement2", help="keep rows with this source ('' = all)")
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rotate", type=int, default=0, choices=(0, 90, 180, 270))
    args = ap.parse_args()

    pkg = (ROOT / args.package).resolve()
    sys.path.insert(0, str(pkg))
    P = importlib.import_module("preprocess")
    M = importlib.import_module("model")

    rows = pd.read_csv(ROOT / args.csv)
    if args.source:
        rows = rows[rows.source == args.source]
    rng = np.random.default_rng(args.seed)
    groups = rng.choice(np.sort(rows.group.unique()), size=args.n, replace=False)
    pick = pd.concat([rows[rows.group == g].sample(1, random_state=args.seed) for g in groups]).reset_index(drop=True)

    with tempfile.TemporaryDirectory() as tmp:
        files = []
        for i, f in enumerate(pick.file_name):
            src = ROOT / "data" / f
            if args.rotate:
                dst = Path(tmp) / f"q{i}.jpg"
                upright(src).rotate(args.rotate, expand=True).save(dst, quality=95)  # no EXIF: pixels turned
                files.append(str(dst))
            else:
                files.append(str(src))
        q = pd.DataFrame({"file_name": files, "Latitude": pick.Latitude, "Longitude": pick.Longitude})
        q.to_csv(Path(tmp) / "query.csv", index=False)
        t0 = time.time()
        X, Y = P.prepare_data(str(Path(tmp) / "query.csv"))  # what the leaderboard runs
        model = M.Model()
        pred = np.array(model.predict(X))
        secs = time.time() - t0

        # the same forward pass, opened up: which way was up, and which gallery photos were matched
        net = model.model
        with torch.inference_mode():
            x = model._batch_to_input(list(X))
            turn = net.orient(x).argmax(1).numpy() * 90 if net.orient is not None else np.zeros(len(x), int)
            xu = net.upright(x)
            r = net.retrieval
            if hasattr(r, "backbones"):
                sim = sum(torch.nn.functional.normalize(b(xu).float(), dim=-1) @ getattr(r, f"gallery_feats_{i}").float().T
                          for i, b in enumerate(r.backbones)) / len(r.backbones)
            else:
                sim = r.embed(xu) @ r.gallery_feats.float().T
            top, idx = sim.topk(r.k, dim=1)
            w = torch.softmax(top / r.tau, dim=1)
            gxy = r.gallery_xy.float()
            gal_ll = M.xy_to_latlon(gxy).numpy()
            assert np.allclose(M.xy_to_latlon((w.unsqueeze(-1) * gxy[idx]).sum(1)).numpy(), pred, atol=1e-6)

    gal = pd.read_csv(ROOT / "data" / GALLERY_CSV[len(gal_ll)])
    assert haversine_m(gal[["Latitude", "Longitude"]].to_numpy(), gal_ll).max() < 0.5, "gallery order mismatch"
    truth = pick[["Latitude", "Longitude"]].to_numpy()
    err = haversine_m(pred, truth)

    out = []
    for i in range(len(pick)):
        j = int(idx[i, 0])
        out.append(dict(example=i + 1, file=pick.file_name[i], true_lat=truth[i, 0], true_lon=truth[i, 1],
                        pred_lat=pred[i, 0], pred_lon=pred[i, 1], error_m=err[i], turn_undone_deg=int(turn[i]),
                        best_match=gal.file_name[j], best_match_sim=float(top[i, 0]), best_match_weight=float(w[i, 0]),
                        best_match_dist_m=float(haversine_m(gal_ll[[j]], truth[[i]])[0])))
    R = pd.DataFrame(out)
    pd.set_option("display.width", 250)
    print(f"{args.package}: {len(pick)} photos from {args.csv} (source {args.source or 'all'}), rotated {args.rotate} deg, "
          f"gallery {len(gal_ll)} photos; {secs:.1f} s incl. loading")
    print(R[["example", "file", "error_m", "turn_undone_deg", "best_match", "best_match_sim", "best_match_weight"]]
          .round(3).to_string(index=False))
    print(f"mean error {err.mean():.1f} m, median {np.median(err):.1f} m")

    od = ROOT / "experiments" / "demo"
    od.mkdir(parents=True, exist_ok=True)
    stem = f"{args.package}_{args.source or 'all'}_seed{args.seed}" + (f"_rot{args.rotate}" if args.rotate else "")
    R.to_csv(od / f"{stem}.csv", index=False)
    draw(R, files, gal, gal_ll, od / f"{stem}.png", args.rotate)
    print("wrote", od / f"{stem}.png")


def draw(R: pd.DataFrame, files: list, gal: pd.DataFrame, gal_ll: np.ndarray, out: Path, rotate: int) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, SOFT, BLUE, ORANGE, GREY = "#172033", "#5F687A", "#2346C8", "#A84C17", "#C9CCD3"
    plt.rcParams.update({"font.family": "Arial", "font.size": 17, "text.color": INK})
    n = len(R)
    cols = 3 if n > 4 else 2
    rows = int(np.ceil(n / cols))
    fig = plt.figure(figsize=(16.6, 7.4), dpi=100, facecolor="#F7F6F2")
    gs = fig.add_gridspec(rows, cols + 1, width_ratios=[1] * cols + [1.15], wspace=0.08, hspace=0.36,
                          left=0.01, right=0.99, top=0.93, bottom=0.02)
    lon0, lat0 = -75.1915, 39.9518
    kx, ky = np.cos(np.radians(lat0)) * 111320.0, 110540.0

    def xy(lat, lon):
        return (np.asarray(lon) - lon0) * kx, (np.asarray(lat) - lat0) * ky

    for i, r in R.iterrows():
        sub = gs[i // cols, i % cols].subgridspec(1, 2, wspace=0.04)
        for k, (img, cap) in enumerate(((Image.open(files[i]), "query"),
                                        (upright(ROOT / "data" / r.best_match), "best match"))):
            if k == 0:
                img = ImageOps.exif_transpose(img).convert("RGB")
            ax = fig.add_subplot(sub[0, k])
            ax.imshow(img)
            ax.set_xticks([]), ax.set_yticks([])
            for s in ax.spines.values():
                s.set_color(GREY)
            ax.set_xlabel(cap, fontsize=17, color=SOFT, labelpad=2)
        fig.text(fig.axes[-2].get_position().x0, fig.axes[-2].get_position().y1 + 0.012,
                 f"{r.example} · error {r.error_m:.1f} m", fontsize=21, fontweight="bold", color=INK)
    ax = fig.add_subplot(gs[:, cols])
    gx, gy = xy(gal_ll[:, 0], gal_ll[:, 1])
    ax.scatter(gx, gy, s=6, color=GREY, lw=0, zorder=1)
    tx, ty = xy(R.true_lat, R.true_lon)
    px, py = xy(R.pred_lat, R.pred_lon)
    for i in range(len(R)):
        ax.plot([tx[i], px[i]], [ty[i], py[i]], color=INK, lw=1.5, zorder=2)
    ax.scatter(tx, ty, s=150, color=BLUE, edgecolor="#F7F6F2", lw=2, zorder=3, label="true (phone GPS)")
    ax.scatter(px, py, s=170, marker="X", color=ORANGE, edgecolor="#F7F6F2", lw=1.5, zorder=4, label="predicted")
    for i in range(len(R)):
        ax.annotate(str(R.example[i]), (tx[i], ty[i]), xytext=(9, 7), textcoords="offset points", fontsize=20,
                    fontweight="bold", color=BLUE, zorder=5)
    ax.set_facecolor("#FCFBF8")
    ax.set_aspect("equal")
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.plot([gx.min(), gx.min() + 50], [gy.min() - 12] * 2, color=INK, lw=3)
    ax.text(gx.min() + 25, gy.min() - 20, "50 m", ha="center", va="top", fontsize=17, color=SOFT)
    ax.legend(loc="upper left", bbox_to_anchor=(0, 1.08), ncol=2, frameon=False, fontsize=17, handletextpad=0.2,
              columnspacing=0.8)
    if rotate:
        fig.text(0.01, 0.975, f"queries turned {rotate}° before the model saw them", fontsize=15, color=SOFT)
    fig.savefig(out, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
