#!/usr/bin/env python3
"""
Evaluate a submission (model.py + preprocess.py [+ weights]) on one or more CSVs exactly the way the
course evaluator does (it imports ``Proj A Template 2/eval_project_a.py`` and reuses its loading code),
and report the full distance summary (mean / median / p90 / within-X m), timing and CPU threads.

Also provides the trivial reference: predicting the training-set mean location for every image.

Examples
--------
python -I evaluate.py --name B0_course_baseline_weights --model "Proj A Template 2/tested baseline/model.py" \
    --preprocess "Proj A Template 2/tested baseline/preprocess.py" \
    --weights "Proj A Template 2/tested baseline/model.pth" --csv data/val.csv data/test.csv
python -I evaluate.py --name B-1_constant_mean --constant-mean data/train.csv --csv data/val.csv data/test.csv
python -I evaluate.py --name final --model submission/model.py --preprocess submission/preprocess.py \
    --weights submission/model.pth --csv data/test.csv --device cpu --threads 2
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from common import distance_summary  # noqa: E402

EVAL_PATH = ROOT / "Proj A Template 2" / "eval_project_a.py"


def _import(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model")
    ap.add_argument("--preprocess")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--constant-mean", default=None, help="CSV whose mean lat/lon is predicted for every image")
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--device", default=None, help="force e.g. 'cpu' (backend is CPU-only)")
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    ap.add_argument("--out", default="experiments/eval_results.jsonl")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    ev = _import(EVAL_PATH, "course_eval")

    results = {"name": args.name, "threads": torch.get_num_threads()}
    pred_dir = ROOT / "experiments" / args.name
    pred_dir.mkdir(parents=True, exist_ok=True)
    if args.constant_mean:
        mean = np.asarray(ev._load_raw_lat_lon(args.constant_mean)).mean(0)
        for csv in args.csv:
            true = np.asarray(ev._load_raw_lat_lon(csv))
            pred = np.repeat(mean[None], len(true), 0)
            results[Path(csv).stem] = distance_summary(pred, true)
            np.save(pred_dir / f"{Path(csv).stem}_pred.npy", pred)
    else:
        model_mod = _import(Path(args.model), "student_model_a")
        pre_mod = _import(Path(args.preprocess), "student_preproc_a")
        t = time.perf_counter()
        model = ev._instantiate_model(model_mod, weights_path_override="__no_weights__.pth")
        if args.device and hasattr(model, "to"):
            model.to(torch.device(args.device))
            if hasattr(model, "device"):
                model.device = torch.device(args.device)
        model = ev._load_checkpoint(model, args.weights)
        results["load_s"] = time.perf_counter() - t
        for csv in args.csv:
            t = time.perf_counter()
            X, _ = pre_mod.prepare_data(csv)
            prep_s = time.perf_counter() - t
            preds, infer_s, avg_ms = ev._predict_in_batches(model, list(X), batch_size=args.batch_size)
            true = np.asarray(ev._load_raw_lat_lon(csv))
            np.save(pred_dir / f"{Path(csv).stem}_pred.npy", ev._ensure_pairs(preds))
            summ = distance_summary(ev._ensure_pairs(preds), true)
            summ.update({"preprocess_s": prep_s, "infer_s": infer_s, "infer_ms_per_img": avg_ms,
                         "course_eval_avg_distance_m": ev.compute_metrics(preds, true.tolist())["avg_distance_m"]})
            results[Path(csv).stem] = summ

    for key, val in results.items():
        if isinstance(val, dict):
            extra = ""
            if "preprocess_s" in val:
                extra = f"  | preprocess {val['preprocess_s']:.1f}s, inference {val['infer_s']:.1f}s " \
                        f"({val['infer_ms_per_img']:.1f} ms/img)"
            print(f"[{args.name}] {key:>10s}: n={val['n']:4d}  mean {val['mean_m']:7.2f} m  median "
                  f"{val['median_m']:7.2f} m  p90 {val['p90_m']:7.2f} m  <=25m {val['within_25m']:.0%}{extra}")
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps(results) + "\n")


if __name__ == "__main__":
    main()
