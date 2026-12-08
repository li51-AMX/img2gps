#!/usr/bin/env python3
"""
What the 6 Dec photos (data/supp2_dec6.csv, 703 photos, README section 10) tell us. Retrieval only.

1. Independent test of the deployed gallery (G6/G7_all_supp_repaired: 1,751 photos, the leaderboard package
   submission_ensemble_dec5): the new photos as queries, by zone and by distance to the nearest gallery photo.
2. Does adding the 6 Dec photos help on OTHER days? Queries that share no day with them:
   * the 269 photos of 5 Dec against the older photos, with and without the 6 Dec photos in the gallery;
   * the 1,830 frames of 3 Dec against the deployed gallery and the enlarged one (2,454 photos);
   * the 10 course-staff photos (queried against our photos only).
3. Retrieval settings (MegaLoc weight w, k, tau) on the three independent cross-day sets of step 2.

Galleries: G4/G5_all_repaired (1,482 older photos), G6/G7_all_supp_repaired (+ 5 Dec), G8/G9_all_supp2_repaired
(+ 6 Dec; audited with scripts/audit_gps_labels.py --csv all_supp2.csv). Query descriptors come from
experiments/feats/<arch>/ (eval_retrieval.py's cache).

    .venv/bin/python -I scripts/eval_supp2.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import eval_new_photos as E  # noqa: E402  (load_gallery, query, predict, the metre frame)

A = E.A
N_OLD, N_DEC5 = 1482, 269
ZONES = {"A": (-50, 14, 90, 122), "B": (-72, -36, 35, 85), "C": (-105, -64, -165, -30), "D": (108, 145, 0, 45),
         "E": (0, 82, -122, -28)}
DEPLOYED = dict(w=0.5, k=5, tau=0.02)


def zone_of(Y):
    z = np.array(["other"] * len(Y), dtype=object)
    for n, (x0, x1, y0, y1) in ZONES.items():
        z[(Y[:, 0] >= x0) & (Y[:, 0] <= x1) & (Y[:, 1] >= y0) & (Y[:, 1] <= y1)] = n
    return z


def sims(fq, fg, rows=None):
    return [(fq[a] @ (fg[a] if rows is None else fg[a][rows]).T).numpy() for a in (0, 1)]


def err(S, Yg, Yq, mask=None, **kw):
    kw = {**DEPLOYED, **kw}
    m = np.ones((1, S[0].shape[1]), bool) if mask is None else mask
    return np.linalg.norm(E.predict(*S, Yg, m, **kw) - Yq, axis=1)


def summ(e):
    return f"{e.mean():5.1f} m (median {np.median(e):4.1f}, > 25 m {100 * (e > 25).mean():3.0f} %, n={len(e)})"


def main() -> None:
    pd.set_option("display.width", 250)
    all2 = pd.read_csv(A.DATA / "all_supp2_repaired.csv")
    own = (all2.source != "starter").to_numpy()
    older = E.load_gallery("G4_megaloc_all_repaired", "G5_boq_all_repaired")
    dep = E.load_gallery("G6_megaloc_all_supp_repaired", "G7_boq_all_supp_repaired")
    full = E.load_gallery("G8_megaloc_all_supp2_repaired", "G9_boq_all_supp2_repaired")
    n_full = len(full[1])
    no5 = np.r_[np.arange(N_OLD), np.arange(N_OLD + N_DEC5, n_full)]  # older + 6 Dec (5 Dec left out)

    f6, _ = E.query("supp2_dec6.csv")
    Y6 = full[1][N_OLD + N_DEC5:]  # audited labels of the 6 Dec photos (one photo moved by the audit)
    f5, Y5 = E.query("supp_dec5.csv")
    fv, Yv = [], []
    for c in ("video_train.csv", "video_test.csv"):
        f, y = E.query(c)
        fv.append(f)
        Yv.append(y)
    fv = [torch.cat([fv[0][a], fv[1][a]]) for a in (0, 1)]
    Yv = np.concatenate(Yv)
    st = np.where(~own)[0]

    # 1. independent test of the deployed gallery
    S6 = sims(f6, dep[0])
    e6 = err(S6, dep[1], Y6)
    z6 = zone_of(Y6)
    dmin = np.sqrt(((Y6[:, None] - dep[1][own[:N_OLD + N_DEC5]][None]) ** 2).sum(-1)).min(1)
    print("1. 6 Dec photos vs the deployed gallery (1,751 photos), ensemble k=5:", summ(e6))
    print("   MegaLoc k=1:", summ(err(S6, dep[1], Y6, w=1.0, k=1, tau=0.005)))
    for z in ("C", "E", "B", "other"):
        if (z6 == z).any():
            print(f"   zone {z:5s}: {summ(e6[z6 == z])}")
    for lo, hi in ((0, 10), (10, 20), (20, 40)):
        m = (dmin >= lo) & (dmin < hi)
        print(f"   nearest gallery photo {lo}-{hi} m away: {summ(e6[m])}")

    # 2. does adding the 6 Dec photos help on other days?
    rows = []
    S5o = sims(f5, older[0])
    S5n = sims(f5, full[0], no5)
    Svd, Svf = sims(fv, dep[0]), sims(fv, full[0])
    Ssd, Ssf = sims([dep[0][a][st] for a in (0, 1)], dep[0]), sims([full[0][a][st] for a in (0, 1)], full[0])
    for setting, kw in (("ensemble k=5 (deployed)", {}), ("MegaLoc k=1", dict(w=1.0, k=1, tau=0.005))):
        rows.append({"setting": setting,
                     "5 Dec photos: older": err(S5o, older[1], Y5, **kw).mean(),
                     "5 Dec photos: older + 6 Dec": err(S5n, full[1][no5], Y5, **kw).mean(),
                     "3 Dec frames: deployed": err(Svd, dep[1], Yv, **kw).mean(),
                     "3 Dec frames: + 6 Dec": err(Svf, full[1], Yv, **kw).mean(),
                     "video_test: deployed": err(Svd, dep[1], Yv, **kw)[-409:].mean(),
                     "video_test: + 6 Dec": err(Svf, full[1], Yv, **kw)[-409:].mean(),
                     "staff: deployed": err(Ssd, dep[1], dep[1][st], np.broadcast_to(own[None, :len(dep[1])], (len(st), len(dep[1]))), **kw).mean(),
                     "staff: + 6 Dec": err(Ssf, full[1], full[1][st], np.broadcast_to(own[None, :n_full], (len(st), n_full)), **kw).mean()})
    R = pd.DataFrame(rows)
    print("\n2. adding the 6 Dec photos, queries from other days (mean error, m)")
    print(R.round(2).T.to_string(header=False))
    R.to_csv(A.EXP / "supp2_eval.csv", index=False)

    # 3. settings on the three independent cross-day sets
    grid = []
    for w in (1.0, 0.75, 0.5):
        for k in (1, 3, 5, 10):
            for tau in ((0.005,) if k == 1 else (0.005, 0.01, 0.02, 0.05)):
                kw = dict(w=w, k=k, tau=tau)
                grid.append(dict(megaloc_weight=w, k=k, tau=tau,
                                 dec6_vs_deployed=err(S6, dep[1], Y6, **kw).mean(),
                                 dec5_vs_older_plus_dec6=err(S5n, full[1][no5], Y5, **kw).mean(),
                                 frames_vs_full=err(Svf, full[1], Yv, **kw).mean()))
    G = pd.DataFrame(grid)
    G["mean_of_three"] = G[["dec6_vs_deployed", "dec5_vs_older_plus_dec6", "frames_vs_full"]].mean(axis=1)
    print("\n3. settings, three independent cross-day sets (best 10 by their mean)")
    print(G.sort_values("mean_of_three").head(10).round(2).to_string(index=False))
    print("deployed:", G[(G.megaloc_weight == 0.5) & (G.k == 5) & (G.tau == 0.02)].round(2).to_string(index=False, header=False))
    G.to_csv(A.EXP / "supp2_settings.csv", index=False)


if __name__ == "__main__":
    main()
