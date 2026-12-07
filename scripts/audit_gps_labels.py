#!/usr/bin/env python3
"""
Audit and repair the GPS labels of our photos (exploratory component, README section 8).

Why: some photos carry GPS labels that are 30-110 m off although the iPhone reported 3-17 m accuracy, e.g. a
whole capture point that jumps 60 m and back within seconds, or photos stamped with a stale fix from minutes
earlier. The retrieval model then matches the right scene and reports the wrong place.

How (no image is labelled by hand, nothing from the test data is used):
  1. Sessions = photos of one collector + phone + day, sorted by capture time.
  2. Walking feasibility: consecutive labels of a session must be reachable on foot,
     |g_j - g_i| <= SLACK + VMAX * (t_j - t_i). Among all feasible chains, keep the one with the largest weight.
  3. Visual support (decides WHICH side of a walking conflict is wrong): each photo's weight is
     max(WMIN, 1 + BETA * support), support = (#confident matches from OTHER sessions whose label is within
     AGREE m of this photo's label) - (#those farther than DISAGREE m). Confident = MegaLoc+BoQ cosine >= TAU,
     compass headings within 45 deg, top 3. Vision never moves a label that is walking-consistent.
  4. Capture-point vote: if at least half of a capture point's photos fall off the chain, all of them do.
  5. Photos off the chain get the time interpolation of their chain neighbours; the change is kept only if it
     exceeds MIN_MOVE m (smaller moves are within GPS noise). Steps 3-5 run twice (support re-computed with the
     repaired labels of the partner photos).

Descriptors come from the gallery runs (experiments/G4_megaloc_all, G5_boq_all: all.csv in file order), so the
script needs no network forward pass.

    .venv/bin/python -I scripts/audit_gps_labels.py                    # data/label_audit.csv + summary
    .venv/bin/python -I scripts/audit_gps_labels.py --write-galleries  # + experiments/<gallery>_repaired
                                                                        # + data/all_repaired.csv
Outputs:
  data/label_audit.csv     one row per photo: flagged, repaired lat/lon, moved_m, visual support, gps_error_m
                           (data/label_audit_<csv stem>.csv for another --csv)
  data/all_repaired.csv    all.csv with repaired Latitude/Longitude (originals kept as Latitude_gps/Longitude_gps)
  experiments/<run>_repaired/gallery.pt   same descriptors, repaired gallery_xy (for make_submission.py)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "submission"))
import model as M  # noqa: E402  (latlon_to_xy / xy_to_latlon, the frame the submission uses)

DATA, EXP = ROOT / "data", ROOT / "experiments"


def to_m(lat, lon) -> np.ndarray:
    ll = torch.tensor(np.stack([np.asarray(lat, float), np.asarray(lon, float)], 1))
    return M.latlon_to_xy(ll).numpy() * M.SCALE_M


def to_latlon(P: np.ndarray) -> np.ndarray:
    return M.xy_to_latlon(torch.tensor(P / M.SCALE_M)).numpy()


def repair(G0, T, sess, grp, own, S, H, *, vmax, slack, beta, tau, agree, disagree, wmin, min_move,
           group_vote, iters=2, look=80):
    dh = np.abs((H[:, None] - H[None] + 180) % 360 - 180)
    ok = (sess[:, None] != sess[None]) & own[:, None] & own[None] & (dh <= 45) & (S >= tau)
    Sm = np.where(ok, S, -9)
    idx = np.argsort(-Sm, 1)[:, :3]
    matches = [[j for j in idx[i] if ok[i, j]] for i in range(len(S))]
    G = G0.copy()
    for _ in range(iters):
        sup = np.zeros(len(G))
        for i, Mi in enumerate(matches):
            if Mi:
                d = np.linalg.norm(G[Mi] - G0[i], axis=1)
                sup[i] = (d <= agree).sum() - (d > disagree).sum()
        w = np.maximum(wmin, 1 + beta * sup)
        Gn, out = G0.copy(), np.zeros(len(G), bool)
        for s in np.unique(sess[own]):
            I = np.where(sess == s)[0]
            I = I[np.argsort(T[I], kind="stable")]
            P, t, ww, n = G0[I], T[I], w[I], len(I)
            best, prev = ww.copy(), -np.ones(n, int)
            for j in range(n):
                for i in range(max(0, j - look), j):
                    if t[j] - t[i] > 900:
                        continue
                    if np.linalg.norm(P[j] - P[i]) <= slack + vmax * (t[j] - t[i]) and best[i] + ww[j] > best[j]:
                        best[j], prev[j] = best[i] + ww[j], i
            j, keep = int(best.argmax()), []
            while j >= 0:
                keep.append(j)
                j = prev[j]
            m = np.zeros(n, bool)
            m[keep] = True
            if group_vote:
                gI = grp[I]
                for g in np.unique(gI[~m]):
                    if (~m[gI == g]).mean() >= 0.5:
                        m[gI == g] = False
            inl = I[m]
            for k in I[~m]:
                fx = np.array([np.interp(T[k], T[inl], G0[inl, d]) for d in (0, 1)])
                if np.linalg.norm(fx - G0[k]) > min_move:
                    out[k], Gn[k] = True, fx
        G = Gn
    return G, out, sup, np.array([len(m) for m in matches])


DEFAULTS = dict(vmax=1.5, slack=15.0, beta=1.0, tau=0.35, agree=20.0, disagree=40.0, wmin=0.05, min_move=30.0,
                group_vote=True)


def load_inputs(csv: str = "all.csv", galleries: str = "G4_megaloc_all,G5_boq_all") -> dict:
    """Photos of `csv`, their sessions/times/labels in metres, and the descriptor-ensemble similarity matrix."""
    a = pd.read_csv(DATA / csv)
    md = pd.read_csv(DATA / "metadata_clean.csv")
    device = dict(zip(md.image_path, md.device))
    src = a.source.to_numpy(dtype=object)
    sess = np.array([f"{s}|{device.get(f, '?')}|{d[:10]}" for s, f, d in zip(src, a.file_name, a.datetime)], dtype=object)
    T = (pd.to_datetime(a.datetime, utc=True) - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds().to_numpy()
    G0 = to_m(a.Latitude, a.Longitude)
    S, feats, runs = 0.0, [], galleries.split(",")
    for run in runs:
        gal = torch.load(EXP / run / "gallery.pt", map_location="cpu")
        assert len(gal["gallery_feats"]) == len(a), f"{run} does not hold {csv}"
        # labels pass through float32 lat/lon in prepare_data, hence the 1 m tolerance
        assert np.allclose(gal["gallery_xy"].double().numpy() * M.SCALE_M, G0, atol=1.0), f"{run}: photo order differs"
        f = F.normalize(gal["gallery_feats"].float(), dim=-1)
        feats.append(f)
        S = S + (f @ f.T).numpy() / len(runs)
    return dict(a=a, src=src, own=src != "starter", sess=sess, T=T, G0=G0, S=S, feats=feats, runs=runs,
                grp=a.group.to_numpy(), H=a.heading_deg.to_numpy())


def run_repair(D: dict, **kw):
    p = {**DEFAULTS, **kw}
    return repair(D["G0"], D["T"], D["sess"], D["grp"], D["own"], D["S"], D["H"], **p)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default="all.csv")
    ap.add_argument("--galleries", default="G4_megaloc_all,G5_boq_all", help="descriptor sources (all.csv order)")
    ap.add_argument("--vmax", type=float, default=1.5, help="m/s, brisk walking")
    ap.add_argument("--slack", type=float, default=15.0, help="m, GPS noise allowance")
    ap.add_argument("--beta", type=float, default=1.0, help="weight of visual support (0 = trajectory only)")
    ap.add_argument("--tau", type=float, default=0.35, help="cosine threshold for a confident visual match")
    ap.add_argument("--agree", type=float, default=20.0)
    ap.add_argument("--disagree", type=float, default=40.0)
    ap.add_argument("--wmin", type=float, default=0.05)
    ap.add_argument("--min-move", type=float, default=30.0, help="m; smaller corrections are discarded")
    ap.add_argument("--no-group-vote", action="store_true")
    ap.add_argument("--write-galleries", action="store_true")
    args = ap.parse_args()

    D = load_inputs(args.csv, args.galleries)
    a, src, own, sess, G0, runs = D["a"], D["src"], D["own"], D["sess"], D["G0"], D["runs"]
    G, out, sup, nmatch = run_repair(D, vmax=args.vmax, slack=args.slack, beta=args.beta, tau=args.tau,
                                     agree=args.agree, disagree=args.disagree, wmin=args.wmin,
                                     min_move=args.min_move, group_vote=not args.no_group_vote)
    moved = np.linalg.norm(G - G0, axis=1)
    LL = to_latlon(G)
    audit = pd.DataFrame({
        "file_name": a.file_name, "source": src, "session": sess, "group": a.group, "datetime": a.datetime,
        "latitude": a.Latitude, "longitude": a.Longitude, "flagged": out,
        "latitude_repaired": LL[:, 0], "longitude_repaired": LL[:, 1], "moved_m": moved.round(2),
        "visual_support": sup, "n_visual_matches": nmatch, "gps_error_m": a.gps_error_m})
    name = "label_audit.csv" if args.csv == "all.csv" else f"label_audit_{Path(args.csv).stem}.csv"
    audit.to_csv(DATA / name, index=False)

    print(f"flagged {out.sum()} / {own.sum()} photos in {audit[out].group.nunique()} capture points "
          f"({dict(pd.Series(src[out]).value_counts())}); moved median {np.median(moved[out]):.0f} m, "
          f"max {moved.max():.0f} m")
    print("photos with >= 1 confident cross-session match:", int((nmatch[own] > 0).sum()))
    e = a.gps_error_m.to_numpy()
    if out.any():
        r = pd.Series(e[own]).rank().to_numpy()      # AUC of the iPhone-reported accuracy as a detector
        pos = out[own]
        auc = (r[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())
        print(f"iPhone-reported GPS error: flagged median {np.median(e[out]):.1f} m vs others "
              f"{np.median(e[own & ~out]):.1f} m; AUC as a detector {auc:.2f} (0.5 = chance)")
    print("per capture point:", audit[out].groupby("group").agg(n=("moved_m", "size"), moved=("moved_m", "median"))
          .round(0).to_dict("index"))

    if args.write_galleries:
        rep = a.copy()
        rep.insert(rep.columns.get_loc("Latitude"), "Latitude_gps", a.Latitude)
        rep.insert(rep.columns.get_loc("Longitude"), "Longitude_gps", a.Longitude)
        rep["Latitude"], rep["Longitude"], rep["label_repaired"] = LL[:, 0], LL[:, 1], out
        rep.to_csv(DATA / args.csv.replace(".csv", "_repaired.csv"), index=False)
        xy = torch.tensor(G / M.SCALE_M, dtype=torch.float32)
        for run in runs:
            dst = EXP / f"{run}_repaired"
            dst.mkdir(exist_ok=True)
            gal = torch.load(EXP / run / "gallery.pt", map_location="cpu")
            gal["gallery_xy"] = xy
            torch.save(gal, dst / "gallery.pt")
            cfg = json.loads((EXP / run / "config.json").read_text())
            cfg.update(name=dst.name, label_repair={k: v for k, v in vars(args).items() if k != "write_galleries"})
            (dst / "config.json").write_text(json.dumps(cfg, indent=2))
            print("wrote", dst)


if __name__ == "__main__":
    main()
