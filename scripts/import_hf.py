#!/usr/bin/env python3
"""
Import public Img2GPS datasets from Hugging Face (earlier CIS 5190 cohorts, same campus region) as extra
training data.

For every dataset: download its parquet shards one at a time (Hugging Face's converted parquet, which
also covers image-folder repos), decode each image, apply its EXIF orientation, shrink it to a long side
of 512 px (training decodes to ~378x504 anyway), save it as an upright JPEG under
data/images/hf/<slug>/ and delete the shard. Metadata goes to data/hf_meta/<slug>.csv:

    file_name, Latitude, Longitude, source, src_split, orig_w, orig_h, exif_orient, dhash

`dhash` (64-bit difference hash of the 512-px image) is used later by merge_hf.py to drop duplicates,
since many of these repositories re-upload each other's data.

    python -I scripts/import_hf.py maxstiles/Img2GPS CIS-5190-CIA/Training_images ...

Already-imported datasets (meta CSV present) are skipped, so the command can be re-run.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageOps

try:  # some repos store HEIC bytes
    import pillow_heif

    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover
    pass

Image.MAX_IMAGE_PIXELS = 200_000_000
ROOT = Path(__file__).resolve().parents[1]
IMG_DIR = ROOT / "data" / "images" / "hf"
META_DIR = ROOT / "data" / "hf_meta"
RAW_DIR = ROOT / "data_download" / "hf_raw"
LONG_SIDE = 512
UA = {"User-Agent": "img2gps-dataset-import"}

LAT_NAMES = ("latitude", "lat", "gps_latitude", "gpslatitude")
LON_NAMES = ("longitude", "lon", "lng", "long", "gps_longitude", "gpslongitude")


def slug(ds: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", ds).strip("_")


def get_json(url: str):
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
        return json.load(r)


def download(url: str, dst: Path, tries: int = 4) -> None:
    for k in range(tries):
        try:
            tmp = dst.with_suffix(".part")
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as f:
                while chunk := r.read(1 << 22):
                    f.write(chunk)
            tmp.rename(dst)
            return
        except Exception as e:  # pragma: no cover - network
            print(f"    download failed ({e}); retry {k + 1}/{tries}", flush=True)
            time.sleep(5 * (k + 1))
    raise RuntimeError(f"could not download {url}")


def dhash(img: Image.Image) -> str:
    g = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def process_one(args):
    """bytes -> saved JPEG; returns metadata dict or None."""
    raw, out_path = args
    try:
        im = Image.open(io.BytesIO(raw))
        orient = 0
        try:
            orient = int(im.getexif().get(0x0112, 0) or 0)
        except Exception:
            pass
        w0, h0 = im.size
        if im.format == "JPEG":
            im.draft("RGB", (LONG_SIDE, LONG_SIDE))
        im.load()
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((LONG_SIDE, LONG_SIDE), Image.BICUBIC)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        im.save(out_path, "JPEG", quality=90)
        return {"orig_w": w0, "orig_h": h0, "exif_orient": orient, "dhash": dhash(im)}
    except Exception as e:
        return {"error": str(e)[:120]}


def find_col(names, cands):
    low = {n.lower(): n for n in names}
    for c in cands:
        if c in low:
            return low[c]
    return None


def import_dataset(ds: str, workers: int, args_batch: int = 16) -> None:
    s = slug(ds)
    meta_path = META_DIR / f"{s}.csv"
    if meta_path.exists():
        print(f"[skip] {ds}: {meta_path.name} exists", flush=True)
        return
    info = get_json(f"https://datasets-server.huggingface.co/parquet?dataset={urllib.parse.quote(ds)}")
    files = info.get("parquet_files", [])
    print(f"[{ds}] {len(files)} shards, {sum(f['size'] for f in files) / 1e6:.0f} MB, partial={info.get('partial')}",
          flush=True)
    raw_dir = RAW_DIR / s
    raw_dir.mkdir(parents=True, exist_ok=True)
    rows, n_err, t0 = [], 0, time.time()
    with ProcessPoolExecutor(workers) as ex:
        for fi, f in enumerate(files):
            local = raw_dir / f"{f['config']}_{f['split']}_{f['filename']}"
            if not local.exists():
                download(f["url"], local)
            pf = pq.ParquetFile(local)
            names = pf.schema_arrow.names
            img_col = next((n for n in names if str(pf.schema_arrow.field(n).type).startswith("struct<bytes")), None)
            lat_col, lon_col = find_col(names, LAT_NAMES), find_col(names, LON_NAMES)
            if img_col is None or lat_col is None or lon_col is None:
                print(f"    {local.name}: columns {names} -> no image/lat/lon, skipped", flush=True)
                local.unlink()
                continue
            k = 0
            for batch in pf.iter_batches(batch_size=args_batch, columns=[img_col, lat_col, lon_col]):
                d = batch.to_pydict()
                jobs, keep = [], []
                for img, lat, lon in zip(d[img_col], d[lat_col], d[lon_col]):
                    rel = f"images/hf/{s}/{f['split']}_{fi:03d}_{k:05d}.jpg"
                    k += 1
                    if img is None or img.get("bytes") is None or lat is None or lon is None:
                        n_err += 1
                        continue
                    jobs.append((img["bytes"], ROOT / "data" / rel))
                    keep.append((rel, float(lat), float(lon)))
                for (rel, lat, lon), res in zip(keep, ex.map(process_one, jobs)):
                    if "error" in res:
                        n_err += 1
                        continue
                    rows.append({"file_name": rel, "Latitude": lat, "Longitude": lon, "source": f"hf:{ds}",
                                 "src_split": f["split"], **res})
            local.unlink()
            print(f"    shard {fi + 1}/{len(files)} done, {len(rows)} images, {n_err} errors, "
                  f"{time.time() - t0:.0f}s", flush=True)
    META_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(meta_path, index=False)
    try:
        raw_dir.rmdir()
    except OSError:
        pass
    print(f"[{ds}] wrote {len(rows)} rows ({n_err} errors) in {time.time() - t0:.0f}s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--batch", type=int, default=16,
                    help="rows read per parquet batch (full-resolution images are ~5-10 MB each: keep small)")
    ap.add_argument("--nice", type=int, default=10, help="lower CPU priority so the machine stays responsive")
    args = ap.parse_args()
    os.nice(args.nice)
    for ds in args.datasets:
        try:
            import_dataset(ds, args.workers, args.batch)
        except Exception as e:
            print(f"[{ds}] FAILED: {e}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
