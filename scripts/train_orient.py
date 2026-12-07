#!/usr/bin/env python3
"""
Train the orientation classifier that turns rotated test photos upright (model.OrientNet).

Self-supervised on our own upright photos: each training image is turned by a random number of quarter
turns k in {0,1,2,3} (torch.rot90 on H,W, after the usual augmentation incl. small tilts) and the
network predicts k. At inference ``GeoEnsemble.upright`` undoes the predicted rotation.

    python -I scripts/train_orient.py --name O1_orient --train-csv train.csv --val-csv val.csv
    python -I scripts/train_orient.py --name O2_orient_all --train-csv all.csv --val-csv ""

Writes experiments/<name>/model.pth (state_dict of OrientNet: net.*), config.json, metrics.json.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train as TR  # noqa: E402  (shares submission/model.py + preprocess.py)

M = TR.M


def rotate_batch(x: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    out = x.clone()
    for r in (1, 2, 3):
        m = k == r
        if m.any():
            out[m] = torch.rot90(x[m], r, dims=(2, 3))
    return out


@torch.no_grad()
def evaluate(net, loader, device) -> dict:
    """Accuracy for every true rotation, and whether the full pipeline restores the upright image."""
    net.eval()
    correct = np.zeros(4)
    n = 0
    for x, _ in loader:
        for r in range(4):
            xr = rotate_batch(x, torch.full((len(x),), r))
            pred = net(TR.to_input(xr, device)).argmax(1).cpu()
            correct[r] += (pred == r).sum().item()
        n += len(x)
    acc = correct / max(1, n)
    return {"n": n, "acc_per_rotation": [round(a, 4) for a in acc], "acc": round(float(acc.mean()), 4),
            "errors": int(4 * n - correct.sum())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train-csv", default="train.csv")
    ap.add_argument("--val-csv", default="val.csv")
    ap.add_argument("--extra-eval", default="external.csv", help="also report accuracy here ('' = off)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-rot", type=float, default=10.0, help="small random tilt (deg) before the quarter turn")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = TR.resolve_device(args.device)
    out = TR.EXP_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)

    paths, latlon = TR.read_csvs(args.train_csv)
    tf = TR.TrainTransform("strong")
    tf.max_rot = args.max_rot
    kw = dict(num_workers=args.workers, persistent_workers=args.workers > 0)
    train_loader = DataLoader(TR.GeoDataset(paths, latlon, tf, True), batch_size=args.batch_size, shuffle=True,
                              drop_last=True, **kw)

    def eval_loader(spec):
        if not spec:
            return None
        ps, ls = TR.read_csvs(spec)
        return DataLoader(TR.GeoDataset(ps, ls, TR.TrainTransform("none"), True), batch_size=64, **kw)

    val_loader, extra_loader = eval_loader(args.val_csv), eval_loader(args.extra_eval)

    net = M.OrientNet("mobilenet_v3_small", pretrained=True).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=0.01)
    total = args.epochs * len(train_loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + math.cos(math.pi * s / total)))
    hist, t0 = [], time.time()
    for ep in range(1, args.epochs + 1):
        net.train()
        tot, n = 0.0, 0
        for x, _ in train_loader:
            k = torch.randint(0, 4, (len(x),))
            logits = net(TR.to_input(rotate_batch(x, k), device))
            loss = F.cross_entropy(logits, k.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(x)
            n += len(x)
        rec = {"epoch": ep, "loss": tot / n}
        if val_loader is not None:
            rec["val"] = evaluate(net, val_loader, device)
        hist.append(rec)
        print(f"  ep {ep:2d} loss {rec['loss']:.4f}" + (f"  val acc {rec['val']['acc']:.4f}" if "val" in rec else ""),
              flush=True)

    metrics = {"train_s": time.time() - t0, "history": hist}
    if val_loader is not None:
        metrics["val"] = evaluate(net, val_loader, device)
    if extra_loader is not None:
        metrics["extra"] = evaluate(net, extra_loader, device)
    print(json.dumps({k: v for k, v in metrics.items() if k != "history"}, indent=1))
    torch.save({k: v.cpu() for k, v in net.state_dict().items()}, out / "model.pth")
    (out / "config.json").write_text(json.dumps({**vars(args), "kind": "orient",
                                                 "orient_arch": "mobilenet_v3_small", "n_train": len(paths)}, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
