#!/usr/bin/env python3
"""
Turn our own iPhone videos (one spot per clip, camera panned around) into labelled training frames.

For every .MOV in --raw:
  * read the QuickTime metadata: location (com.apple.quicktime.location.ISO6709, one fix per clip,
    4 decimals = about +-5 m), its reported horizontal accuracy, creation date, device;
  * decode the clip (OpenCV applies the rotation matrix, so frames come out upright) and keep the
    sharpest frame (variance of the Laplacian) in every 1/--fps second window, so panning blur is
    avoided and consecutive frames show different headings;
  * center-crop to 3:4 (the aspect ratio of the photos, so the 224x224 squash distorts frames and
    photos identically) and save a JPEG with long side 1008 px and no EXIF (pixels are upright).

Clips outside the test region or with accuracy above --max-gps-error are skipped (reason in the log).
Each clip is one capture point (group). --holdout puts a reproducible share of clips (whole 40 m grid
cells, plus a 20 m buffer kept out of video_train) into split "video_test" for a cross-time check.

    .venv/bin/python -I scripts/extract_video_frames.py --raw data_download/Dataset_video --out data

Writes data/images/video/<clip>_<t>.jpg, data/video_frames.csv (all frames) and data/video_train.csv /
data/video_test.csv (file_name, Latitude, Longitude, ...).
"""

from __future__ import annotations

import argparse
import re
import struct
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import local_xy_m  # noqa: E402

REGION = {"lat_min": 39.9494, "lat_max": 39.9541, "lon_min": -75.1945, "lon_max": -75.1883}
LONG_SIDE = 1008
JPEG_QUALITY = 92
_CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl", b"udta", b"edts", b"dinf"}


# ----------------------------------------------------------------------------- QuickTime metadata
def _atoms(buf: bytes, off: int, end: int):
    while off + 8 <= end:
        size, typ = struct.unpack(">I4s", buf[off:off + 8])
        hdr = 8
        if size == 1:
            size, hdr = struct.unpack(">Q", buf[off + 8:off + 16])[0], 16
        elif size == 0:
            size = end - off
        if size < hdr:
            return
        yield typ, off + hdr, off + size
        off += size


def _walk(buf: bytes, s: int, e: int, out: Dict) -> Dict:
    keys: List[str] = []
    for typ, a, b in _atoms(buf, s, e):
        if typ == b"meta":  # QuickTime meta (no version field) or ISO full box (4 zero bytes)
            _walk(buf, a + 4 if buf[a:a + 4] == b"\0\0\0\0" else a, b, out)
        elif typ == b"keys":
            n, p = struct.unpack(">I", buf[a + 4:a + 8])[0], a + 8
            for _ in range(n):
                ks = struct.unpack(">I", buf[p:p + 4])[0]
                keys.append(buf[p + 8:p + ks].decode(errors="replace"))
                p += ks
        elif typ == b"ilst":
            for t2, c, d in _atoms(buf, a, b):
                idx = struct.unpack(">I", t2)[0]
                for t3, x, y in _atoms(buf, c, d):
                    if t3 == b"data" and 0 < idx <= len(keys):
                        out[keys[idx - 1]] = buf[x + 8:y].decode(errors="replace")
        elif typ == b"mvhd":
            if buf[a] == 0:
                _, _, ts, du = struct.unpack(">IIII", buf[a + 4:a + 20])
            else:
                _, _, ts, du = struct.unpack(">QQIQ", buf[a + 4:a + 32])
            out["duration_s"] = du / ts
        elif typ in _CONTAINERS:
            _walk(buf, a, b, out)
    return out


def read_mov_metadata(path: Path) -> Dict:
    data = path.read_bytes()
    for typ, s, e in _atoms(data, 0, len(data)):
        if typ == b"moov":
            meta = _walk(data, s, e, {})
            break
    else:
        return {}
    loc = meta.get("com.apple.quicktime.location.ISO6709", "")
    m = re.match(r"([+-]\d+(?:\.\d+)?)([+-]\d+(?:\.\d+)?)", loc)
    acc = meta.get("com.apple.quicktime.location.accuracy.horizontal")
    return {
        "lat": float(m.group(1)) if m else np.nan,
        "lon": float(m.group(2)) if m else np.nan,
        "gps_error_m": float(acc) if acc else np.nan,
        "datetime": meta.get("com.apple.quicktime.creationdate", ""),
        "device": meta.get("com.apple.quicktime.model", ""),
        "duration_s": meta.get("duration_s", np.nan),
    }


# ----------------------------------------------------------------------------- frames
def _sharpness(frame: np.ndarray) -> float:
    g = cv2.cvtColor(cv2.resize(frame, (frame.shape[1] // 4, frame.shape[0] // 4)), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(g, cv2.CV_64F).var())


def _crop_3x4(frame: np.ndarray) -> np.ndarray:
    h, w = frame.shape[:2]
    if h >= w:  # portrait: keep the full width, crop the height to 4/3 of it
        nh = min(h, round(w * 4 / 3))
        top = (h - nh) // 2
        frame = frame[top:top + nh]
    else:
        nw = min(w, round(h * 4 / 3))
        left = (w - nw) // 2
        frame = frame[:, left:left + nw]
    h, w = frame.shape[:2]
    s = LONG_SIDE / max(h, w)
    return cv2.resize(frame, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def extract_clip(args) -> List[Dict]:
    path, img_dir, data_dir, fps_out = args
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    win = max(1, round(fps / fps_out))
    best: Dict[int, tuple] = {}
    i = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        if i % 3 == 0:  # sharpness on every 3rd frame is enough (10 candidates per second)
            ok, fr = cap.retrieve()
            if ok:
                w_idx, sh = i // win, _sharpness(fr)
                if w_idx not in best or sh > best[w_idx][0]:
                    best[w_idx] = (sh, i, fr)
        i += 1
    cap.release()
    rows = []
    for w_idx, (sh, fi, fr) in sorted(best.items()):
        name = f"{path.stem}_{fi / fps:05.1f}s.jpg"
        out = img_dir / name
        cv2.imwrite(str(out), _crop_3x4(fr), [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        rows.append({"file_name": str(out.relative_to(data_dir)), "clip": path.stem, "t_s": fi / fps,
                     "sharpness": sh, "frame_h": fr.shape[0], "frame_w": fr.shape[1]})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data_download/Dataset_video")
    ap.add_argument("--out", default="data")
    ap.add_argument("--fps", type=float, default=1.0, help="frames kept per second of video")
    ap.add_argument("--max-gps-error", type=float, default=50.0)
    ap.add_argument("--min-rel-sharpness", type=float, default=0.15,
                    help="drop frames whose sharpness is below this share of the clip median (blur)")
    ap.add_argument("--holdout", type=float, default=0.2, help="share of clips held out as video_test")
    ap.add_argument("--holdout-cell-m", type=float, default=40.0, help="grid cell size for the holdout")
    ap.add_argument("--buffer-m", type=float, default=20.0,
                    help="clips this close to a held-out clip are kept out of video_train")
    ap.add_argument("--seed", type=int, default=5190)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--from-existing", action="store_true",
                    help="skip decoding: rebuild the CSVs from frames already in data/images/video "
                         "(sharpness recomputed on the saved frames)")
    args = ap.parse_args()

    data_dir = Path(args.out)
    img_dir = data_dir / "images" / "video"
    img_dir.mkdir(parents=True, exist_ok=True)
    clips = sorted(p for p in Path(args.raw).iterdir() if p.suffix.lower() == ".mov")

    meta = []
    for p in clips:
        m = read_mov_metadata(p)
        reason = ""
        if not np.isfinite(m.get("lat", np.nan)):
            reason = "no_gps"
        elif not (REGION["lat_min"] <= m["lat"] <= REGION["lat_max"]
                  and REGION["lon_min"] <= m["lon"] <= REGION["lon_max"]):
            reason = "outside_region"
        elif m["gps_error_m"] > args.max_gps_error:
            reason = "gps_error"
        meta.append({"clip": p.stem, "raw_path": str(p), **m, "drop_reason": reason})
    meta = pd.DataFrame(meta)
    for _, r in meta[meta["drop_reason"] != ""].iterrows():
        print(f"skip {r['clip']}: {r['drop_reason']} ({r['gps_error_m']:.0f} m)")
    keep = meta[meta["drop_reason"] == ""].reset_index(drop=True)

    # Cross-time check: hold out whole grid cells of clips; clips within --buffer-m of a held-out clip are
    # left out of video_train too (split "buffer"), so no clip of the same spot and time sits on both
    # sides. The final model uses every clip (video_frames.csv).
    x, y = local_xy_m(keep["lat"].to_numpy(), keep["lon"].to_numpy(), 39.9518, -75.1915)
    cell = (np.floor(x / args.holdout_cell_m).astype(int) * 1000 + np.floor(y / args.holdout_cell_m).astype(int))
    rng = np.random.default_rng(args.seed)
    held = np.zeros(len(keep), dtype=bool)
    for c in rng.permutation(np.unique(cell)):
        if held.sum() >= args.holdout * len(keep):
            break
        held |= cell == c
    d_held = np.array([np.hypot(x[held] - x[i], y[held] - y[i]).min() for i in range(len(keep))])
    keep["split"] = np.where(held, "video_test", np.where(d_held < args.buffer_m, "buffer", "train"))

    frames = []
    if args.from_existing:
        for f in sorted(img_dir.glob("*.jpg")):
            m = re.match(r"(.+)_(\d+\.\d)s$", f.stem)
            im = cv2.imread(str(f))
            frames.append({"file_name": str(f.relative_to(data_dir)), "clip": m.group(1),
                           "t_s": float(m.group(2)), "sharpness": _sharpness(im)})
    else:
        jobs = [(Path(p), img_dir, data_dir, args.fps) for p in keep["raw_path"]]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for k, rows in enumerate(pool.map(extract_clip, jobs), 1):
                frames.extend(rows)
                if k % 10 == 0 or k == len(jobs):
                    print(f"{k}/{len(jobs)} clips, {len(frames)} frames", flush=True)
    fr = pd.DataFrame(frames).merge(keep, on="clip")
    med = fr.groupby("clip")["sharpness"].transform("median")
    blurry = fr["sharpness"] < args.min_rel_sharpness * med
    for f in fr["file_name"][blurry]:
        (data_dir / f).unlink(missing_ok=True)
    fr = fr[~blurry].copy()
    fr["group"] = "video_" + fr["clip"]
    fr["source"] = "video"
    fr["heading_deg"] = np.nan
    fr = fr.rename(columns={"lat": "Latitude", "lon": "Longitude"})
    cols = ["file_name", "Latitude", "Longitude", "source", "group", "split", "heading_deg", "gps_error_m",
            "datetime", "clip", "t_s", "sharpness", "device"]
    fr[cols].to_csv(data_dir / "video_frames.csv", index=False)
    for split, name in [("train", "video_train.csv"), ("video_test", "video_test.csv")]:
        fr.loc[fr["split"] == split, cols].to_csv(data_dir / name, index=False)
    meta.to_csv(data_dir / "video_clips.csv", index=False)
    print(f"{len(keep)}/{len(meta)} clips kept; {len(fr)} frames ({int(blurry.sum())} blurry dropped); "
          + ", ".join(f"{k}: {(keep['split'] == k).sum()} clips / {(fr['split'] == k).sum()} frames"
                     for k in ["train", "buffer", "video_test"]))


if __name__ == "__main__":
    main()
