#!/usr/bin/env python3
"""
Retrieval-level evaluation of the GPS label repair (README section 8), with ablations and sensitivity.

Gallery = our 1,472 photos (descriptors from experiments/G4_megaloc_all + G5_boq_all, cosine averaged, k = 5,
tau = 0.02 as in submission_ensemble), labelled either as recorded or as repaired by audit_gps_labels.py.
Queries carry labels that the repair never touches:
  * video_train frames (3 Dec, 1,421): every frame near a repaired photo is here. NOTE: the three repair
    settings that were compared during development (max walking speed 1.5 / 1.8 / 2.5 m/s, visual threshold,
    with or without the extra rules) were chosen on these frames, so treat them as a development set.
  * video_test frames (409): spatially held-out cells; no repaired photo lies near them, so they can only
    show that the repair does no harm elsewhere.
  * the 10 course-staff photos (another season and photographer), queried against our photos only.
Frame descriptors are computed once and cached by eval_retrieval.py's helper (experiments/feats/<arch>/).

    .venv/bin/python -I scripts/eval_label_repair.py --device mps
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_gps_labels as A  # noqa: E402
import eval_retrieval as ER  # noqa: E402

ZONES = {"A (Walnut St, 34th -> Woodland Walk)": (-50, 14, 90, 122), "B (34th St at Chancellor Walk)": (-72, -36, 35, 85)}
VARIANTS = [
    ("labels as recorded", None),
    ("repaired (default)", {}),
    ("  without visual support (trajectory only)", dict(beta=0.0)),
    ("  without capture-point vote", dict(group_vote=False)),
    ("  without 30 m minimum move", dict(min_move=0.0)),
    ("  without vote and minimum move", dict(group_vote=False, min_move=0.0)),
    ("  max walking speed 1.8 m/s", dict(vmax=1.8)),
    ("  max walking speed 2.5 m/s, slack 20 m", dict(vmax=2.5, slack=20.0)),
    ("  visual threshold 0.30", dict(tau=0.30)),
    ("  visual threshold 0.40", dict(tau=0.40)),
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    D = A.load_inputs()
    own, G0 = D["own"], D["G0"]
    archs = {"G4_megaloc_all": "megaloc", "G5_boq_all": "boq"}
    dev = ER.TR.resolve_device(args.device)
    sims, Yq, split = [], None, None
    for run, f_g in zip(D["runs"], D["feats"]):
        Q = ER.descriptors(archs[run], ["video_train.csv", "video_test.csv"], dev, ER.TR.EXP_DIR / "feats" / archs[run])
        fq = torch.cat([Q["video_train.csv"]["f"], Q["video_test.csv"]["f"]]).float()
        sims.append((torch.nn.functional.normalize(fq, dim=-1) @ f_g.T).numpy())
        y = torch.cat([Q["video_train.csv"]["y"], Q["video_test.csv"]["y"]]).double().numpy()
        Yq = A.to_m(y[:, 0], y[:, 1])
        split = np.r_[np.zeros(len(Q["video_train.csv"]["f"]), bool), np.ones(len(Q["video_test.csv"]["f"]), bool)]
    Sv = sum(sims) / len(sims)
    st = np.where(~own)[0]

    def pred(Sq, Yg, k=5, tau=0.02):
        Sm = np.where(own[None], Sq, -9)
        i = np.argsort(Sm, 1)[:, -k:]
        v = np.take_along_axis(Sm, i, 1)
        w = np.exp((v - v.max(1, keepdims=True)) / tau)
        w /= w.sum(1, keepdims=True)
        return (w[..., None] * Yg[i]).sum(1)

    zm = {z: (Yq[:, 0] >= x0) & (Yq[:, 0] <= x1) & (Yq[:, 1] >= y0) & (Yq[:, 1] <= y1) & ~split
          for z, (x0, x1, y0, y1) in ZONES.items()}
    rows = []
    for name, kw in VARIANTS:
        G, out = (G0, np.zeros(len(G0), bool)) if kw is None else A.run_repair(D, **kw)[:2]
        e = np.linalg.norm(pred(Sv, G) - Yq, axis=1)
        es = np.linalg.norm(pred(D["S"][st], G) - G0[st], axis=1)
        rows.append({"labels": name, "photos changed": int(out.sum()),
                     "video_train mean": e[~split].mean(), "video_train >25 m %": 100 * (e[~split] > 25).mean(),
                     **{f"zone {z[0]}": e[m].mean() for z, m in zm.items()},
                     "video_test mean": e[split].mean(), "staff photos mean": es.mean()})
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(f"frames: video_train {(~split).sum()} (zone A {zm[list(ZONES)[0]].sum()}, zone B {zm[list(ZONES)[1]].sum()}), "
          f"video_test {split.sum()}; staff photos {len(st)}; errors in metres (mean)")
    print(R.round(1).to_string(index=False))
    out = ER.TR.EXP_DIR / "label_repair_ablation.csv"
    R.to_csv(out, index=False)
    print("wrote", out)

    # Paired, coverage-matched test: each own photo queried (MegaLoc, k = 1) against the same collector's photos
    # at OTHER capture points, and against the other collectors' photos; kept if both have a photo within 15 m.
    src, grp = D["src"], D["grp"]
    Sm = (D["feats"][0] @ D["feats"][0].T).numpy()
    same = (src[:, None] == src[None]) & (grp[:, None] != grp[None]) & own[None]
    other = (src[:, None] != src[None]) & own[None]
    print("\npaired test (MegaLoc, k = 1), mean / median error in metres:")
    for name, Y in (("recorded labels", G0), ("repaired labels", A.run_repair(D)[0])):
        Dm = np.linalg.norm(Y[:, None] - Y[None], axis=-1)
        q = own & (np.where(same, Dm, 1e9).min(1) < 15) & (np.where(other, Dm, 1e9).min(1) < 15)
        r = [np.linalg.norm(Y[np.where(M_, Sm, -9).argmax(1)] - Y, axis=1)[q] for M_ in (same, other)]
        print(f"  {name}: {q.sum()} photos | same collector {r[0].mean():.1f} / {np.median(r[0]):.1f} | "
              f"other collectors {r[1].mean():.1f} / {np.median(r[1]):.1f}, > 25 m {100 * (r[1] > 25).mean():.0f} %")


if __name__ == "__main__":
    main()
