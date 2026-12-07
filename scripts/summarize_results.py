#!/usr/bin/env python3
"""Aggregate experiments/results.csv (+ evaluate.py references) into a markdown table.

Runs named <config>_s<seed> are grouped and reported as mean +- std over seeds.
Writes experiments/RESULTS.md and prints it.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"


def fmt(series: pd.Series) -> str:
    s = series.dropna()
    if s.empty:
        return "-"
    if len(s) == 1:
        return f"{s.iloc[0]:.1f}"
    return f"{s.mean():.1f} ± {s.std(ddof=1):.1f}"


def main() -> None:
    lines = ["# Experiment results (grouped capture-point split)", ""]

    ref_path = EXP / "eval_results.jsonl"
    if ref_path.exists():
        lines += ["## Reference predictors (evaluated through the course evaluator code path)", "",
                  "| name | val mean (m) | val median (m) | test mean (m) | test median (m) | external mean (m) |",
                  "|---|---|---|---|---|---|"]
        for line in ref_path.read_text().splitlines():
            r = json.loads(line)
            v, t, e = r.get("val", {}), r.get("test", {}), r.get("external", {})
            cells = [d.get(k) for d, k in ((v, "mean_m"), (v, "median_m"), (t, "mean_m"), (t, "median_m"),
                                            (e, "mean_m"))]
            lines.append(f"| {r['name']} | " + " | ".join("-" if c is None else f"{c:.1f}" for c in cells) + " |")
        lines.append("")

    res_path = EXP / "results.csv"
    if res_path.exists():
        df = pd.read_csv(res_path)
        df = df[~df["name"].str.startswith("_")].drop_duplicates("name", keep="last")
        df["config"] = df["name"].map(lambda n: re.sub(r"_s\d+$", "", n))
        rows = []
        for cfg, g in df.groupby("config", sort=False):
            first = g.iloc[0]
            rows.append({
                "config": cfg, "seeds": len(g), "arch": first["arch"], "target": first["target"],
                "loss": first["loss"], "aug": first["aug"], "upright": first["exif_transpose"],
                "epochs": first["epochs"], "train": first["train"],
                "val mean (m)": fmt(g["val_mean_m"]), "val median (m)": fmt(g["val_median_m"]),
                "val p90 (m)": fmt(g["val_p90_m"]), "test mean (m)": fmt(g["test_mean_m"]),
                "train min": f"{g['train_min'].mean():.1f}",
            })
        table = pd.DataFrame(rows)
        lines += ["## Training runs (val = model selection; test only for final comparisons)", "",
                  table.to_markdown(index=False), ""]

    out = "\n".join(lines)
    (EXP / "RESULTS.md").write_text(out)
    print(out)


if __name__ == "__main__":
    main()
