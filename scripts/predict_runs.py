#!/usr/bin/env python3
"""
Score saved training runs (experiments/<run>/model.pth, trained on the train split only) on held-out
CSVs using the submission's preprocessing, optionally as a prediction-averaging ensemble.

Saves experiments/<name>/<split>_pred.npy and appends to experiments/eval_results.jsonl.

  python -I scripts/predict_runs.py --runs C3_convnext_tiny --csv data/test.csv data/external.csv
  python -I scripts/predict_runs.py --runs C3_convnext_tiny C4_efficientnet_v2_s --name E1_ens \
      --csv data/val.csv data/test.csv data/external.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from common import add_submission_to_path, distance_summary  # noqa: E402

add_submission_to_path()
import model as M  # noqa: E402
import preprocess as PP  # noqa: E402

EXP = ROOT / "experiments"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--name", default=None, help="result name (default: the single run's name)")
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    args = ap.parse_args()
    name = args.name or (args.runs[0] if len(args.runs) == 1 else "+".join(args.runs))
    device = torch.device(args.device)

    nets = []
    for run in args.runs:
        cfg = json.loads((EXP / run / "config.json").read_text())
        assert cfg["codec"] == "metric", f"{run}: only metric-target runs are compatible with the submission"
        net = M.GeoRegressor(arch=cfg["arch"], pretrained=False, dropout=cfg["dropout"])
        net.load_state_dict(torch.load(EXP / run / "model.pth", map_location="cpu"))
        nets.append(net.to(device).eval())

    mean = torch.tensor(M.IMAGENET_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(M.IMAGENET_STD, device=device).view(1, 3, 1, 1)
    out_dir = EXP / name
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {"name": name, "runs": args.runs}
    for csv in args.csv:
        X, y = PP.prepare_data(csv)
        preds = []
        with torch.inference_mode():
            for i in range(0, len(X), 64):
                x = (X[i:i + 64].to(device).float() / 255.0 - mean) / std
                xy = torch.stack([n(x) for n in nets]).mean(0).float().cpu()
                preds.append(M.xy_to_latlon(xy).numpy())
        pred = np.concatenate(preds)
        true = PP.read_table(csv)[1]  # float64 labels (y from prepare_data is float32)
        stem = Path(csv).stem
        np.save(out_dir / f"{stem}_pred.npy", pred)
        results[stem] = distance_summary(pred, true)
        s = results[stem]
        print(f"[{name}] {stem:>9s}: n={s['n']:4d} mean {s['mean_m']:6.2f} m  median {s['median_m']:6.2f} m  "
              f"p90 {s['p90_m']:6.2f} m  <=25m {s['within_25m']:.0%}")
    with (EXP / "eval_results.jsonl").open("a") as f:
        f.write(json.dumps(results) + "\n")


if __name__ == "__main__":
    main()
