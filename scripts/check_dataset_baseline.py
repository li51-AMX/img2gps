#!/usr/bin/env python3
"""
Judge a dataset the way the course says it will: train the course's own baseline on it and compare with
the course's toy data (README section 5). Uses `Proj A Template 2/tested baseline/` unchanged: ResNet-18
(ImageNet), MSE on z-scored lat/lon, Adam 1e-3, StepLR(5, 0.1), batch 32; 2 epochs (the spec) and 10
(train.py's default); 3 seeds.

Test photos are stored as the iPhone writes them (landscape pixels + EXIF 6), like the toy data:
  A. our 16-17 Nov test split (224 photos, capture points not in any train split), truth = audited labels
  B. the course's 10 toy photos (another photographer, phone and season)
  C. the 3 Dec video_test frames (409 frames at spots held out from the video split; another day than every
     photo), taken from data/hf_dataset/video/ where they are stored like the toy data

    .venv/bin/python -I scripts/check_dataset_baseline.py \
        --train "v2 export=data/hf_dataset/train" --train "toy data=Proj A Template 2/train"

Each --train is <label>=<folder or CSV readable by the baseline's prepare_data>. Needs the ResNet-18 ImageNet
weights (downloaded by torchvision on first use). Writes experiments/dataset_check/<--name>.csv.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
TOY = ROOT / "Proj A Template 2" / "train"
sys.path.insert(0, str(ROOT / "Proj A Template 2" / "tested baseline"))
import preprocess as P  # noqa: E402  (course code)
import train as T  # noqa: E402
from model import NormalizedRegressor  # noqa: E402


def haversine_m(p: np.ndarray, t: np.ndarray) -> np.ndarray:
    p, t = np.radians(p), np.radians(t)
    a = np.sin((t[:, 0] - p[:, 0]) / 2) ** 2 + np.cos(p[:, 0]) * np.cos(t[:, 0]) * np.sin((t[:, 1] - p[:, 1]) / 2) ** 2
    return 2 * 6371000 * np.arcsin(np.sqrt(a))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", action="append", required=True, help="<label>=<folder or CSV>")
    ap.add_argument("--epochs", default="2,10")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--name", default="check")
    args = ap.parse_args()

    out = ROOT / "experiments" / "dataset_check"
    out.mkdir(parents=True, exist_ok=True)
    a = pd.read_csv(ROOT / "data" / "all_supp_repaired.csv")
    ta = a[a.split == "test"][["file_name", "Latitude", "Longitude"]].copy()
    ta["file_name"] = [str(ROOT / "data" / f) for f in ta.file_name]
    ta.to_csv(out / "eval_nov_test.csv", index=False)
    tests_src = {"A: Nov test split": out / "eval_nov_test.csv", "B: course toy photos": TOY}
    vmeta = ROOT / "data" / "hf_dataset" / "video" / "metadata.csv"
    if vmeta.exists():  # C: 3 Dec frames at held-out spots, stored like the toy data (another day than every photo)
        clips = set(pd.read_csv(ROOT / "data" / "video_test.csv")["clip"])
        vt = pd.read_csv(vmeta)
        vt = vt[vt.video_clip.isin(clips)][["file_name", "Latitude", "Longitude"]].copy()
        vt["file_name"] = [str(vmeta.parent / f) for f in vt.file_name]
        vt.to_csv(out / "eval_video_test.csv", index=False)
        tests_src["C: 3 Dec video_test frames"] = out / "eval_video_test.csv"

    dev = T.resolve_device()
    tests, rows = {}, []
    for spec in args.train:
        label, path = spec.split("=", 1)
        path = (ROOT / path) if not Path(path).is_absolute() else Path(path)
        P._GLOBAL_NORM_STATS = None  # the first prepare_data call sets the target normalisation, as in train.py
        Xtr, Ytr = P.prepare_data(str(path))
        print(f"{label}: {len(Xtr)} training images", flush=True)
        if not tests:
            tests = {k: P.prepare_data(str(v)) for k, v in tests_src.items()}
        stats = P.get_global_norm_stats()
        const = Ytr.double().mean(0).numpy()
        for k, (_, Yt) in tests.items():
            rows.append(dict(train=f"constant ({label} mean)", epochs=0, seed=0, test=k,
                             mean_m=float(haversine_m(np.tile(const, (len(Yt), 1)), Yt.double().numpy()).mean())))
        for epochs in map(int, args.epochs.split(",")):
            for seed in map(int, args.seeds.split(",")):
                torch.manual_seed(seed)
                np.random.seed(seed)
                m = NormalizedRegressor(pretrained=True)
                m.set_normalization(stats)
                m = m.to(dev)
                opt = torch.optim.Adam(m.parameters(), lr=1e-3)
                sch = torch.optim.lr_scheduler.StepLR(opt, step_size=5, gamma=0.1)
                t0 = time.time()
                for _ in range(epochs):
                    T.train_one_epoch(m, Xtr, Ytr, 32, True, opt, torch.nn.MSELoss(), dev)
                    sch.step()
                m.eval()
                for k, (Xt, Yt) in tests.items():
                    if Path(path).resolve() == TOY.resolve() and k.startswith("B"):
                        continue  # trained on these photos
                    with torch.no_grad():
                        pr = torch.cat([m(Xt[i:i + 64].to(dev)).cpu() for i in range(0, len(Xt), 64)])
                    rows.append(dict(train=label, epochs=epochs, seed=seed, test=k,
                                     mean_m=float(haversine_m(pr.double().numpy(), Yt.double().numpy()).mean())))
                print(f"  {epochs} epochs, seed {seed}: {time.time() - t0:.0f} s", flush=True)
        del Xtr, Ytr
    R = pd.DataFrame(rows)
    R.to_csv(out / f"{args.name}.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.groupby(["train", "epochs", "test"]).mean_m.agg(["mean", "std"]).round(1).unstack("test").to_string())


if __name__ == "__main__":
    main()
