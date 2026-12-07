#!/usr/bin/env python3
"""
Rotated copies of evaluation CSVs, to check that a submission copes with turned test photos.

Every image is made upright (EXIF applied), turned by a random multiple of 90 degrees (seeded) and
saved as a JPEG without EXIF, so nothing tells the model how it was turned. Writes
<out>/<name>_rotated.csv (image_path, Latitude, Longitude, k = quarter turns) for the course evaluator:

    python -I scripts/make_rotated_eval.py --csv val test external --out data/rot_eval
    python -I "Proj A Template 2/eval_project_a.py" --model submission/model.py \
        --preprocess submission/preprocess.py --weights submission/model.pth --csv data/rot_eval/test_rotated.csv
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
TURN = {1: Image.Transpose.ROTATE_90, 2: Image.Transpose.ROTATE_180, 3: Image.Transpose.ROTATE_270}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", default=["val", "test", "external"])
    ap.add_argument("--out", default="data/rot_eval")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = ROOT / args.out
    (out / "img").mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    for name in args.csv:
        df = pd.read_csv(ROOT / "data" / f"{name}.csv")
        rows = []
        for f, lat, lon in zip(df.file_name, df.Latitude, df.Longitude):
            with Image.open(ROOT / "data" / f) as im:
                im = ImageOps.exif_transpose(im).convert("RGB")
            k = rng.randrange(4)
            if k:
                im = im.transpose(TURN[k])
            dst = out / "img" / f"{name}_{Path(f).stem}_rot{90 * k}.jpg"
            im.save(dst, quality=95)
            rows.append((str(dst), lat, lon, k))
        pd.DataFrame(rows, columns=["image_path", "Latitude", "Longitude", "k"]).to_csv(out / f"{name}_rotated.csv",
                                                                                     index=False)
        print(f"{name}: {len(rows)} images -> {out / f'{name}_rotated.csv'}")


if __name__ == "__main__":
    main()
