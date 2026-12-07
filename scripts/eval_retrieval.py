#!/usr/bin/env python3
"""
Offline evaluation of a retrieval descriptor (section 7, "Place-recognition retrieval"): k-nearest-neighbour
geolocation against a gallery of labelled photos, with k and the softmax temperature chosen on the FIRST
query set (val) only; the other query sets are reported at that setting.

    python -I scripts/eval_retrieval.py --arch megaloc                  # current submission's descriptor
    python -I scripts/eval_retrieval.py --arch boq
    python -I scripts/eval_retrieval.py --arch dinov2_vitb14            # previous (generic) descriptor
    python -I scripts/eval_retrieval.py --arch megaloc --k 1 --tau 0.005   # fixed setting, no search

Default protocol (keep it, so numbers stay comparable): gallery = train split photos (data/train.csv);
queries = val (photos at other capture points), test (same), video_test (video frames of another day,
3 Dec: the gallery photos cover those spots, no frame is ever in the gallery), external (the 10 course
starter photos: another season and photographer). Descriptors are computed with the weights rounded to float16, exactly as the
submission stores them, and cached in experiments/feats/<arch>/<csv stem>.pt (delete to recompute).
Inputs are the upright images from preprocess.prepare_data; the orientation network is not involved
(for the end-to-end number, package with make_submission.py and run evaluate.py).

Numbers to beat (megaloc, this protocol): val 9.9, test 12.0, video_test 15.4, external 21.2 m (mean).
To try a new descriptor: add it to build_backbone() in submission/model.py (any module returning one
vector per image), then run this script with --arch <name>.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train as TR  # noqa: E402  (submission/model.py + preprocess.py)
from common import distance_summary  # noqa: E402

M, PP = TR.M, TR.PP


def descriptors(arch: str, csvs: list, device: torch.device, cache: Path) -> dict:
    cache.mkdir(parents=True, exist_ok=True)
    todo = [c for c in csvs if not (cache / f"{Path(c).stem}.pt").exists()]
    if todo:
        net, _ = M.build_backbone(arch, pretrained=True)
        with torch.no_grad():
            for p in net.parameters():
                p.copy_(p.half().float())
        net = net.to(device).eval()
        for c in todo:
            X, y = PP.prepare_data(str(TR.DATA_DIR / c))
            t0, out = time.time(), []
            with torch.inference_mode():
                for i in range(0, len(X), 16):
                    out.append(F.normalize(net(TR.to_input(X[i:i + 16], device)).float(), dim=-1).cpu())
            torch.save({"f": torch.cat(out).half(), "y": torch.as_tensor(np.asarray(y, dtype=np.float64))},
                       cache / f"{Path(c).stem}.pt")
            print(f"  {arch}: {c} -> {len(X)} descriptors in {time.time() - t0:.0f}s", flush=True)
        del net
    return {c: torch.load(cache / f"{Path(c).stem}.pt") for c in csvs}


def knn_predict(fq: torch.Tensor, fg: torch.Tensor, yg: np.ndarray, k: int, tau: float) -> np.ndarray:
    sim = fq.float() @ fg.float().T
    top, idx = sim.topk(min(k, sim.shape[1]), dim=1)
    w = torch.softmax(top / tau, dim=1).double().numpy()
    return (w[..., None] * yg[idx.numpy()]).sum(1)  # weighted mean of lat/lon (= of local metres)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", default="megaloc", help="any retrieval arch known to model.build_backbone")
    ap.add_argument("--gallery", default="train.csv", help="comma-separated CSVs in data/")
    ap.add_argument("--queries", default="val.csv,test.csv,video_test.csv,external.csv",
                    help="comma-separated CSVs in data/; (k, tau) are chosen on the first one")
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--tau", type=float, default=None)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    gal, qs = args.gallery.split(","), args.queries.split(",")
    D = descriptors(args.arch, gal + qs, TR.resolve_device(args.device), TR.EXP_DIR / "feats" / args.arch)
    fg = torch.cat([D[c]["f"] for c in gal])
    yg = np.concatenate([D[c]["y"].numpy() for c in gal])

    if args.k is not None and args.tau is not None:
        k, tau, how = args.k, args.tau, "fixed"
    else:
        grid = [(k, t) for k in (1, 3, 5, 10, 20) for t in (0.005, 0.01, 0.02, 0.05, 0.1)]
        sel = qs[0]
        scores = {(k, t): distance_summary(knn_predict(D[sel]["f"], fg, yg, k, t), D[sel]["y"].numpy())["mean_m"]
                  for k, t in grid}
        k, tau = min(scores, key=scores.get)
        how = f"chosen on {sel}"

    res = {"arch": args.arch, "gallery": gal, "n_gallery": int(len(yg)), "k": k, "tau": tau, "selection": how}
    print(f"\n{args.arch}: gallery {'+'.join(gal)} ({len(yg)} images), k={k}, tau={tau} ({how})")
    print(f"{'query set':18s} {'n':>5s} {'mean':>7s} {'median':>7s} {'p90':>7s} {'<=25m':>6s}")
    for c in qs:
        s = distance_summary(knn_predict(D[c]["f"], fg, yg, k, tau), D[c]["y"].numpy())
        res[c] = s
        print(f"{Path(c).stem:18s} {s['n']:5d} {s['mean_m']:7.1f} {s['median_m']:7.1f} {s['p90_m']:7.1f} "
              f"{100 * s['within_25m']:5.0f}%")
    out = TR.EXP_DIR / "feats" / args.arch / f"results_{'+'.join(Path(c).stem for c in gal)}.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
