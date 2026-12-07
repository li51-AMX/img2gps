#!/usr/bin/env python3
"""
Step 1 of the data pipeline: convert raw phone photos into a uniform image store + raw metadata.

For every raw photo (HEIC via pillow-heif, or JPEG):
  * read EXIF: GPS latitude/longitude, GPS horizontal positioning error, altitude, compass heading
    (GPSImgDirection), capture time and device;
  * hash the raw bytes (md5) for duplicate detection;
  * write a downscaled JPEG (long side 1008 px) in the *same on-disk format the iPhone/backend JPEGs
    use*: pixels stored in sensor (landscape) orientation plus an EXIF Orientation tag (6 = portrait).
    This lets local evaluation reproduce exactly what the leaderboard backend feeds a model, including
    for the provided baseline, which ignores the Orientation tag. GPS EXIF is *not* copied into the
    output files so that nothing but pixels can reach the model.

No rows are dropped here. Cleaning and splitting happen in ``clean_and_split.py``.

Usage:
    .venv/bin/python -I scripts/build_dataset.py --raw data_download/Dataset \
        --starter "Proj A Template 2/train" --out data
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:  # pragma: no cover
    print("pillow-heif is required for HEIC input: pip install pillow-heif", file=sys.stderr)
    raise

RAW_EXTS = {".heic", ".heif", ".jpg", ".jpeg", ".png"}
LONG_SIDE = 1008
JPEG_QUALITY = 92

# EXIF tag ids
TAG_ORIENTATION = 0x0112
TAG_MAKE, TAG_MODEL = 0x010F, 0x0110
IFD_EXIF, IFD_GPS = 0x8769, 0x8825
TAG_DATETIME_ORIGINAL, TAG_OFFSET_TIME_ORIGINAL = 0x9003, 0x9011
TAG_FOCAL_35MM = 0xA405
GPS_LAT_REF, GPS_LAT, GPS_LON_REF, GPS_LON = 1, 2, 3, 4
GPS_ALT, GPS_IMG_DIR, GPS_HPOS_ERR = 6, 17, 31


def slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return slug or "root"


def _dms_to_deg(dms, ref) -> Optional[float]:
    try:
        d, m, s = (float(v) for v in dms)
    except Exception:
        return None
    val = d + m / 60.0 + s / 3600.0
    if isinstance(ref, bytes):
        ref = ref.decode(errors="ignore")
    if str(ref).strip().upper() in ("S", "W"):
        val = -val
    return val


def _float(v) -> Optional[float]:
    try:
        return float(v)
    except Exception:
        return None


def read_exif(im: Image.Image) -> Dict:
    ex = im.getexif()
    gps = ex.get_ifd(IFD_GPS)
    exif_ifd = ex.get_ifd(IFD_EXIF)
    out: Dict = {
        "exif_orientation": ex.get(TAG_ORIENTATION),
        "make": ex.get(TAG_MAKE),
        "device": ex.get(TAG_MODEL),
        "focal_35mm": exif_ifd.get(TAG_FOCAL_35MM),
        "lat": None, "lon": None, "altitude_m": None, "heading_deg": None, "gps_error_m": None,
        "datetime": None,
    }
    if gps:
        if GPS_LAT in gps and GPS_LON in gps:
            out["lat"] = _dms_to_deg(gps[GPS_LAT], gps.get(GPS_LAT_REF, "N"))
            out["lon"] = _dms_to_deg(gps[GPS_LON], gps.get(GPS_LON_REF, "E"))
        out["altitude_m"] = _float(gps.get(GPS_ALT))
        out["heading_deg"] = _float(gps.get(GPS_IMG_DIR))
        out["gps_error_m"] = _float(gps.get(GPS_HPOS_ERR))
    dt = exif_ifd.get(TAG_DATETIME_ORIGINAL)
    if dt:
        off = exif_ifd.get(TAG_OFFSET_TIME_ORIGINAL)
        try:
            parsed = datetime.strptime(str(dt).strip(), "%Y:%m:%d %H:%M:%S")
            out["datetime"] = parsed.isoformat() + (str(off) if off else "")
        except ValueError:
            out["datetime"] = str(dt)
    return out


def to_backend_format(upright: Image.Image) -> Tuple[Image.Image, int]:
    """Return (stored pixels, EXIF orientation) mimicking an iPhone JPEG.

    Portrait (h > w): pixels rotated 90 deg counter-clockwise and tagged Orientation=6, so that
    ``exif_transpose`` (rotate 90 deg clockwise) restores the upright view. Landscape: stored as-is (tag 1).
    """
    if upright.height > upright.width:
        return upright.transpose(Image.Transpose.ROTATE_90), 6
    return upright, 1


def process_one(task: Tuple[str, str, str, bool]) -> Dict:
    src, dst, source, overwrite = task
    src_p, dst_p = Path(src), Path(dst)
    rec: Dict = {"raw_path": src, "image_path": None, "source": source, "readable": False, "error": ""}
    try:
        data = src_p.read_bytes()
        rec["md5"] = hashlib.md5(data).hexdigest()
        rec["raw_bytes"] = len(data)
        with Image.open(src_p) as im:
            rec.update(read_exif(im))
            w, h = im.size
            if rec.get("exif_orientation") in (5, 6, 7, 8):
                w, h = h, w
            rec["orig_w"], rec["orig_h"] = w, h  # upright size of the original photo
            if overwrite or not dst_p.exists():
                if im.format == "JPEG":
                    im.draft("RGB", (LONG_SIDE, LONG_SIDE))
                im.load()
                upright = ImageOps.exif_transpose(im).convert("RGB")
                scale = LONG_SIDE / max(upright.size)
                if scale < 1:
                    new_size = (round(upright.width * scale), round(upright.height * scale))
                    upright = upright.resize(new_size, Image.LANCZOS, reducing_gap=3.0)
                stored, orient = to_backend_format(upright)
                exif = Image.Exif()
                exif[TAG_ORIENTATION] = orient
                dst_p.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst_p.with_suffix(".tmp.jpg")
                stored.save(tmp, "JPEG", quality=JPEG_QUALITY, exif=exif.tobytes())
                tmp.replace(dst_p)
        rec["readable"] = True
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


def collect_tasks(raw_root: Path, starter: Optional[Path], out_dir: Path, overwrite: bool) -> List[Tuple]:
    tasks = []
    sources = []
    if raw_root.exists():
        subdirs = sorted(p for p in raw_root.iterdir() if p.is_dir())
        sources += [(d.name, d) for d in subdirs]
        if any(p.suffix.lower() in RAW_EXTS for p in raw_root.iterdir() if p.is_file()):
            sources.append((raw_root.name, raw_root))
    if starter is not None and starter.exists():
        sources.append(("starter", starter))
    for name, folder in sources:
        slug = "starter" if name == "starter" else slugify(name)
        files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in RAW_EXTS
                       and not p.name.startswith("."))
        for f in files:
            rel = Path("images") / slug / (f.stem + ".jpg")
            tasks.append((str(f), str(out_dir / rel), name, overwrite))
    return tasks


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data_download/Dataset", help="folder with one sub-folder per collector/session")
    ap.add_argument("--starter", default="Proj A Template 2/train", help="course starter images (optional)")
    ap.add_argument("--out", default="data")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out).resolve()
    starter = Path(args.starter) if args.starter else None
    tasks = collect_tasks(Path(args.raw), starter, out_dir, args.overwrite)
    print(f"{len(tasks)} raw files found")

    records = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, rec in enumerate(pool.map(process_one, tasks, chunksize=4), 1):
            records.append(rec)
            if i % 100 == 0 or i == len(tasks):
                print(f"  processed {i}/{len(tasks)}", flush=True)

    df = pd.DataFrame(records)
    for (src, dst, _, _), idx in zip(tasks, range(len(df))):
        if df.at[idx, "readable"]:
            df.at[idx, "image_path"] = str(Path(dst).relative_to(out_dir))
    df["raw_path"] = df["raw_path"].map(lambda p: str(Path(p)))
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "raw_metadata.csv", index=False)
    n_bad = int((~df["readable"]).sum())
    print(f"wrote {out_dir / 'raw_metadata.csv'}  ({len(df)} rows, {n_bad} unreadable, "
          f"{int(df['lat'].isna().sum())} without GPS)")
    if n_bad:
        print(df.loc[~df["readable"], ["raw_path", "error"]].to_string())


if __name__ == "__main__":
    main()
