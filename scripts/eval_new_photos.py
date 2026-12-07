#!/usr/bin/env python3
"""
What the 5 Dec photos (data/supp_dec5.csv, 269 photos at zones A/B, README section 9) tell us, retrieval only.

1. Independent test of the label repair: the new photos as queries against our older photos, labelled as
   recorded or as repaired by audit_gps_labels.py. The new photos were taken after the repair was frozen, on
   another day, with another phone, at exactly the repaired spots.
2. Direct check of every repaired label: for each repaired photo, the new photos showing the same scene
   (cosine >= 0.35, compass headings within 45 deg, top 3) carry an independent GPS fix. Is it closer to the
   recorded or to the repaired label?
3. Does adding the new photos to the gallery help on other days? Queries: the 3 Dec video frames
   (video_train, video_test) and the 10 course-staff photos (queried against our photos only). None of them
   is from 5 Dec.
4. Retrieval settings (k, tau, MegaLoc weight in the ensemble) on two cross-day sets: the new photos against
   the older gallery, and the 3 Dec frames against the enlarged gallery.

Galleries: experiments/G4_megaloc_all, G5_boq_all (+ _repaired) for the 1,482 older photos, and
G6_megaloc_all_supp, G7_boq_all_supp (+ _repaired) for those plus the new photos. Descriptors of the frames
and the new photos come from experiments/feats/<arch>/ (eval_retrieval.py's cache).

    .venv/bin/python -I scripts/eval_new_photos.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_gps_labels as A  # noqa: E402

EXP, DATA = A.EXP, A.DATA
ZONES = {"A": (-50, 14, 90, 122), "B": (-72, -36, 35, 85)}
N_OLD = 1482


def load_gallery(meg: str, boq: str):
    g = [torch.load(EXP / r / "gallery.pt", map_location="cpu") for r in (meg, boq)]
    return ([F.normalize(x["gallery_feats"].float(), dim=-1) for x in g], g[0]["gallery_xy"].double().numpy() * A.M.SCALE_M)


def query(csv: str):
    f = [F.normalize(torch.load(EXP / "feats" / a / f"{Path(csv).stem}.pt")["f"].float(), dim=-1) for a in ("megaloc", "boq")]
    y = torch.load(EXP / "feats" / "megaloc" / f"{Path(csv).stem}.pt")["y"].double().numpy()
    return f, A.to_m(y[:, 0], y[:, 1])


def predict(Sm, Sb, Yg, mask, w=0.5, k=5, tau=0.02):
    S = np.where(mask, w * Sm + (1 - w) * Sb, -9)
    i = np.argsort(S, 1)[:, -k:]
    v = np.take_along_axis(S, i, 1)
    e = np.exp((v - v.max(1, keepdims=True)) / tau)
    e /= e.sum(1, keepdims=True)
    return (e[..., None] * Yg[i]).sum(1)


def zone_of(Y):
    z = np.array(["other"] * len(Y), dtype=object)
    for n, (x0, x1, y0, y1) in ZONES.items():
        z[(Y[:, 0] >= x0) & (Y[:, 0] <= x1) & (Y[:, 1] >= y0) & (Y[:, 1] <= y1)] = n
    return z


def main() -> None:
    pd.set_option("display.width", 250)
    all_supp = pd.read_csv(DATA / "all_supp.csv")
    own = (all_supp.source != "starter").to_numpy()
    grp = all_supp.group.to_numpy()
    gals = {
        "older photos, labels as recorded": load_gallery("G4_megaloc_all", "G5_boq_all"),
        "older photos, repaired labels": load_gallery("G4_megaloc_all_repaired", "G5_boq_all_repaired"),
        "older + new photos, labels as recorded": load_gallery("G6_megaloc_all_supp", "G7_boq_all_supp"),
        "older + new photos, repaired labels": load_gallery("G6_megaloc_all_supp_repaired", "G7_boq_all_supp_repaired"),
    }
    # 2. direct check of every repaired label against the new photos' GPS
    D = A.load_inputs("all_supp.csv", "G6_megaloc_all_supp,G7_boq_all_supp")
    Gr, out = A.run_repair(D)[:2]
    S, H, G0, a = D["S"], D["H"], D["G0"], D["a"]
    new = np.arange(N_OLD, len(a))
    chk = []
    for i in np.where(out[:N_OLD])[0]:
        j = new[np.argsort(-S[i, new])[:3]]
        j = [k for k in j if S[i, k] >= 0.35 and abs((H[i] - H[k] + 180) % 360 - 180) <= 45]
        P = G0[j].mean(0) if j else np.full(2, np.nan)
        chk.append(dict(file_name=a.file_name[i], new_photo_matches=len(j),
                        best_cosine=S[i, j].max().round(3) if j else np.nan,
                        dist_to_recorded_m=np.linalg.norm(P - G0[i]).round(1),
                        dist_to_repaired_m=np.linalg.norm(P - Gr[i]).round(1)))
    C = pd.DataFrame(chk)
    C.to_csv(DATA / "label_repair_check_dec5.csv", index=False)
    m = C.new_photo_matches > 0
    print(f"repaired photos: {len(C)}; with a same-scene new photo: {m.sum()}; its GPS is closer to the repaired label "
          f"for {(C.dist_to_repaired_m[m] < C.dist_to_recorded_m[m]).sum()} of them (median distance "
          f"{C.dist_to_repaired_m[m].median():.0f} m vs {C.dist_to_recorded_m[m].median():.0f} m to the recorded label)")

    fn, Yn = query("supp_dec5.csv")
    fv, Yv, split = [], None, []
    for c in ("video_train.csv", "video_test.csv"):
        f, y = query(c)
        fv.append(f)
        Yv = y if Yv is None else np.r_[Yv, y]
        split += [c.split(".")[0]] * len(y)
    fv = [torch.cat([fv[0][a], fv[1][a]]) for a in (0, 1)]
    split, zv, zn = np.array(split), zone_of(Yv), zone_of(Yn)
    st = np.where(~own)[0]
    print(f"queries: {len(Yn)} new photos (zone A {sum(zn == 'A')}, B {sum(zn == 'B')}), "
          f"{len(Yv)} 3 Dec frames (zone A {sum(zv == 'A')}, B {sum(zv == 'B')}), {len(st)} staff photos")

    SET = {"MegaLoc, k=1": dict(w=1.0, k=1, tau=0.005), "ensemble, k=5 (deployed)": dict(w=0.5, k=5, tau=0.02)}
    rows = []
    for gname, (fg, Yg) in gals.items():
        n = len(Yg)
        m_own = own[:n][None]
        Sv = [(fv[a] @ fg[a].T).numpy() for a in (0, 1)]
        Sn = [(fn[a] @ fg[a].T).numpy() for a in (0, 1)]
        Ss = [(fg[a][st] @ fg[a].T).numpy() for a in (0, 1)]
        for sname, kw in SET.items():
            ev = np.linalg.norm(predict(*Sv, Yg, np.ones((1, n), bool), **kw) - Yv, axis=1)
            es = np.linalg.norm(predict(*Ss, Yg, np.broadcast_to(m_own, (len(st), n)), **kw) - Yg[st], axis=1)
            r = {"gallery": gname, "setting": sname,
                 "3 Dec frames": ev.mean(), "> 25 m %": 100 * (ev > 25).mean(),
                 "frames zone A": ev[zv == "A"].mean(), "frames zone B": ev[zv == "B"].mean(),
                 "video_test": ev[split == "video_test"].mean(), "staff": es.mean()}
            if n == N_OLD:
                en = np.linalg.norm(predict(*Sn, Yg, np.ones((1, n), bool), **kw) - Yn, axis=1)
                r.update({"new photos": en.mean(), "new > 25 m %": 100 * (en > 25).mean(),
                          "new zone A": en[zn == "A"].mean(), "new zone B": en[zn == "B"].mean()})
            else:  # leave one capture point out: optimistic (same day and person as the query)
                q = np.arange(N_OLD, n)
                mask = grp[None, :n] != grp[q][:, None]
                Sq = [(fg[a][q] @ fg[a].T).numpy() for a in (0, 1)]
                en = np.linalg.norm(predict(*Sq, Yg, mask, **kw) - Yg[q], axis=1)
                r.update({"new photos": en.mean(), "new > 25 m %": 100 * (en > 25).mean(),
                          "new zone A": en[zn == "A"].mean(), "new zone B": en[zn == "B"].mean()})
            rows.append(r)
    R = pd.DataFrame(rows)
    print("\nmean error in metres (new photos: independent queries for the older galleries; leave one capture point "
          "out, same-day neighbours allowed, for the enlarged ones)")
    print(R.round(1).to_string(index=False))
    R.to_csv(EXP / "new_photos_eval.csv", index=False)

    # 4. settings grid on two cross-day sets
    print("\nsettings: new photos vs older repaired gallery | 3 Dec frames vs enlarged repaired gallery (mean m)")
    fo, Yo = gals["older photos, repaired labels"]
    fe, Ye = gals["older + new photos, repaired labels"]
    Sn = [(fn[a] @ fo[a].T).numpy() for a in (0, 1)]
    Sv = [(fv[a] @ fe[a].T).numpy() for a in (0, 1)]
    grid = []
    for w in (1.0, 0.75, 0.5):
        for k in (1, 3, 5, 10):
            for tau in ((0.005,) if k == 1 else (0.005, 0.01, 0.02, 0.05)):
                en = np.linalg.norm(predict(*Sn, Yo, np.ones((1, N_OLD), bool), w, k, tau) - Yn, axis=1)
                ev = np.linalg.norm(predict(*Sv, Ye, np.ones((1, len(Ye)), bool), w, k, tau) - Yv, axis=1)
                grid.append(dict(megaloc_weight=w, k=k, tau=tau, new_photos=en.mean(), frames=ev.mean(),
                                 frames_video_test=ev[split == "video_test"].mean()))
    Gd = pd.DataFrame(grid)
    Gd["rank_sum"] = Gd.new_photos.rank() + Gd.frames.rank()
    print(Gd.sort_values("rank_sum").round(2).head(12).to_string(index=False))
    print("deployed setting:", Gd[(Gd.megaloc_weight == 0.5) & (Gd.k == 5) & (Gd.tau == 0.02)].round(2).to_string(index=False, header=False))
    Gd.to_csv(EXP / "new_photos_settings.csv", index=False)


if __name__ == "__main__":
    main()
