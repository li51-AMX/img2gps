"""
preprocess.py -- Img2GPS (Project A) submission preprocessing.

Contract (see project spec, Section 2.3.1):
    prepare_data(csv_path) -> (X, y)
        X : uint8 tensor [N, 3, 224, 224], one image per CSV row, same order (never filtered).
        y : float32 tensor [N, 2] of raw [lat, lon] degrees (zeros on the hidden test CSV; unused).

Design notes
------------
* EXIF orientation is applied (``ImageOps.exif_transpose``). iPhone JPEGs store pixels in sensor
  (landscape) orientation plus an Orientation tag (6 for portrait shots). The provided baseline
  ignores the tag and therefore sees every portrait photo rotated by 90 degrees. Making images
  upright gives a canonical view regardless of how the file was written.
* JPEG ``draft`` mode decodes directly at 1/2, 1/4 or 1/8 scale in the DCT domain. A 12 MP photo is
  decoded at roughly 504x378 instead of 4032x3024, which makes CPU preprocessing several times
  faster at no visible quality cost for a 224x224 input.
* Images are resized (squashed) to exactly 224x224, as required. Image (ImageNet) normalisation is
  done inside ``model.py``; X stays uint8 to keep memory 4x smaller than float32.
* Unreadable/missing images do not drop the row (the contract requires one input per row); they
  become a black image and a warning is printed.
"""

from __future__ import annotations

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

try:  # Optional: lets the same code read raw iPhone HEIC files locally. Not needed on the backend.
    import pillow_heif  # type: ignore

    pillow_heif.register_heif_opener()
except Exception:  # pragma: no cover
    pass

IMAGE_SIZE: Tuple[int, int] = (224, 224)  # (width, height)
DRAFT_SIZE: Tuple[int, int] = (256, 256)  # JPEG draft target: decoded image is >= this size
IMAGE_COLUMNS = ["image_path", "filepath", "image", "path", "file_name"]
LAT_COLUMNS = ["Latitude", "latitude", "lat"]
LON_COLUMNS = ["Longitude", "longitude", "lon"]


# --------------------------------------------------------------------------------------------- #
# Image loading                                                                                  #
# --------------------------------------------------------------------------------------------- #
def load_image(path: Union[str, Path], exif_transpose: bool = True,
               draft_size: Optional[Tuple[int, int]] = DRAFT_SIZE) -> Image.Image:
    """Open an image as RGB, optionally upright (EXIF orientation applied), using fast JPEG draft decoding."""
    with Image.open(path) as im:
        if draft_size is not None and im.format == "JPEG":
            im.draft("RGB", draft_size)
        im.load()
        if exif_transpose:
            im = ImageOps.exif_transpose(im)
        return im.convert("RGB")


def image_to_tensor(img: Image.Image, size: Tuple[int, int] = IMAGE_SIZE) -> torch.Tensor:
    """Resize (antialiased bilinear, aspect ratio not preserved) and convert to a uint8 CHW tensor."""
    if img.mode != "RGB":
        img = img.convert("RGB")
    if img.size != size:
        img = img.resize(size, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.uint8)
    return torch.from_numpy(arr.copy()).permute(2, 0, 1).contiguous()


def load_tensor(path: Union[str, Path], exif_transpose: bool = True) -> torch.Tensor:
    return image_to_tensor(load_image(path, exif_transpose=exif_transpose))


# --------------------------------------------------------------------------------------------- #
# CSV handling                                                                                   #
# --------------------------------------------------------------------------------------------- #
def _locate_csv(path: Path) -> Path:
    if path.is_file():
        return path
    candidates = sorted(path.glob("*.csv")) or sorted(path.rglob("*.csv"))
    if not candidates:
        raise FileNotFoundError(f"No CSV file found under {path}")
    return candidates[0]


def _resolve_column(columns: List[str], aliases: List[str]) -> Optional[str]:
    for alias in aliases:
        if alias in columns:
            return alias
    return None


def read_table(path: Union[str, Path]) -> Tuple[List[Path], np.ndarray]:
    """Return (absolute image paths, raw [lat, lon] float64 array) for every row of the CSV."""
    csv_path = _locate_csv(Path(path))
    df = pd.read_csv(csv_path)
    cols = df.columns.tolist()
    image_col = _resolve_column(cols, IMAGE_COLUMNS)
    if image_col is None:
        raise KeyError(f"Could not find any of the columns {IMAGE_COLUMNS} in {cols}")
    lat_col = _resolve_column(cols, LAT_COLUMNS)
    lon_col = _resolve_column(cols, LON_COLUMNS)

    root = csv_path.parent
    paths: List[Path] = []
    for value in df[image_col].tolist():
        p = Path(str(value))
        paths.append(p if p.is_absolute() else (root / p))

    labels = np.zeros((len(df), 2), dtype=np.float64)
    if lat_col is not None:
        labels[:, 0] = pd.to_numeric(df[lat_col], errors="coerce").fillna(0.0).to_numpy()
    if lon_col is not None:
        labels[:, 1] = pd.to_numeric(df[lon_col], errors="coerce").fillna(0.0).to_numpy()
    return paths, labels


def _safe_load_tensor(path: Path, exif_transpose: bool) -> torch.Tensor:
    try:
        return load_tensor(path, exif_transpose=exif_transpose)
    except Exception as exc:  # keep the row; the contract forbids dropping it
        print(f"[preprocess] WARNING: could not read {path}: {exc}", file=sys.stderr)
        return torch.zeros(3, IMAGE_SIZE[1], IMAGE_SIZE[0], dtype=torch.uint8)


def prepare_data(path: str, exif_transpose: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Read a CSV (or a directory containing one) of image paths + GPS labels.

    Returns
    -------
    X : torch.uint8 tensor [N, 3, 224, 224]  (RGB, upright, not normalised)
    y : torch.float32 tensor [N, 2]          (raw latitude/longitude in degrees)
    """
    paths, labels = read_table(path)
    if not paths:
        raise ValueError(f"No rows found in {path}")

    workers = max(1, min(8, os.cpu_count() or 1))
    with ThreadPoolExecutor(max_workers=workers) as pool:  # PIL releases the GIL while decoding
        tensors = list(pool.map(lambda p: _safe_load_tensor(p, exif_transpose), paths))

    X = torch.stack(tensors)
    y = torch.from_numpy(labels.astype(np.float32))
    return X, y
