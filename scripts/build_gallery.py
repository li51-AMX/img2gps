#!/usr/bin/env python3
"""
Build the retrieval gallery (model.Retrieval): frozen DINOv2 features + positions of our labelled photos.

    python -I scripts/build_gallery.py --name G1_vitb_train --csv train.csv          # for evaluation
    python -I scripts/build_gallery.py --name G2_vitb_all --csv all.csv              # for the submission
    python -I scripts/build_gallery.py --name G4_megaloc_all --csv all.csv --arch megaloc   # VPR descriptor

The backbone weights are the official DINOv2 ones rounded to float16 (that is how make_submission.py
stores them), so the gallery features match what the submitted model computes. Writes
experiments/<name>/gallery.pt ({gallery_feats: fp16 [N,D], gallery_xy: fp32 [N,2]}) and config.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import train as TR  # noqa: E402  (submission/model.py + preprocess.py)

M, PP = TR.M, TR.PP


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--csv", default="all.csv", help="comma-separated CSVs in data/")
    ap.add_argument("--arch", default="dinov2_vitb14")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    device = TR.resolve_device(args.device)

    xs, ys = [], []
    for part in args.csv.split(","):
        X, y = PP.prepare_data(str(TR.DATA_DIR / part))
        xs.append(X)
        ys.append(y)
    X, y = torch.cat(xs), torch.cat(ys)

    ret = M.Retrieval(args.arch, n_gallery=len(X))
    ret.backbone, _ = M.build_backbone(args.arch, pretrained=True)
    with torch.no_grad():
        for p in ret.backbone.parameters():
            p.copy_(p.half().float())
    ret = ret.to(device).eval()
    feats, t0 = [], time.time()
    with torch.inference_mode():
        for i in range(0, len(X), 16):
            feats.append(ret.embed(TR.to_input(X[i:i + 16], device)).cpu())
    feats = torch.cat(feats)
    xy = M.latlon_to_xy(y).float()
    out = TR.EXP_DIR / args.name
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"gallery_feats": feats.half(), "gallery_xy": xy}, out / "gallery.pt")
    (out / "config.json").write_text(json.dumps({**vars(args), "kind": "gallery", "n": len(X),
                                                 "dim": feats.shape[1]}, indent=2))
    print(f"[{args.name}] {len(X)} photos, features {tuple(feats.shape)} in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
