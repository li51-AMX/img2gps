#!/usr/bin/env python3
"""
Export our dataset as a Hugging Face ``imagefolder`` dataset (v2, 6 Dec 2026):

    data/hf_dataset/
        README.md                       dataset card (two configs)
        train/ validation/ test/        config "default": our photos, metadata.csv + *.jpg
        video/                          config "video_frames": frames of the 3 Dec videos

What changed from v1 (and why):
* Photos are copied byte for byte from data/images/: landscape pixels + EXIF Orientation = 6, exactly as the
  iPhone writes them and as the course's toy data and backend photos are stored. The course baseline ignores
  EXIF, so a v1-style upright export (pixels rotated, tag removed) teaches it sideways-vs-upright mismatched
  images: trained upright and tested on photos stored like the toy data, the baseline lost 15-35 m
  (scratch check, README section 5).
* Latitude / Longitude are the audited labels (scripts/audit_gps_labels.py, README section 8). The phone's
  original fix stays in Latitude_gps / Longitude_gps, with label_repaired and repair_moved_m.
* The 269 photos of 5 Dec (data/supp_dec5.csv) and the 703 of 6 Dec (data/supp2_dec6.csv) are added, split by
  capture point as clean_and_split.py did for them (data_dec5/, data_dec6/ {train,val,test}.csv).
* Video frames move to their own config (folder video/), stored in the same landscape + EXIF 6 format, so
  the default train split holds photos only.
* The course's 10 starter photos are not ours and are not exported.

Upload (with your own account, after `huggingface-cli login`):

    huggingface-cli upload AMXium/img2gps_ladybugs data/hf_dataset . --repo-type dataset
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

SPLITS = {"train": "train", "val": "validation", "test": "test"}
M_PER_DEG_LAT = 111194.9
M_PER_DEG_LON = M_PER_DEG_LAT * np.cos(np.radians(39.9518))

CARD = """---
license: cc-by-4.0
task_categories:
- image-to-text
tags:
- geolocation
- gps
- image-regression
- visual-place-recognition
- upenn
pretty_name: Penn campus Image2GPS
size_categories:
- 1K<n<10K
configs:
- config_name: default
  default: true
  data_files:
  - split: train
    path: train/*
  - split: validation
    path: validation/*
  - split: test
    path: test/*
- config_name: video_frames
  data_files:
  - split: train
    path: video/*
---

# Penn campus Image2GPS dataset

Street-level smartphone photos taken on the University of Pennsylvania campus, in the region between
33rd & Walnut St and 34th & Spruce St, each labelled with the GPS location where it was taken. Collected
by our team for the CIS 4190/5190 (Fall 2026) Image2GPS project.

## Contents

| config | split | images | capture points |
|---|---|---|---|
{split_rows}
| video_frames | train | {n_frames} frames | {n_clips} clips |

## Collection protocol
* Photos: iPhone main camera, portrait orientation, no zoom. At each capture point the collector stands
  still and takes ~8 photos while turning 360 degrees.
  * 16-17 Nov 2026: three collectors, four iPhone models (iPhone 17, 17 Pro, 16 Plus, 16 Pro Max), {n_nov} photos.
  * 5 Dec 2026: {n_dec5} photos along Walnut St and 34th St (iPhone 17 Pro), taken to check the label audit below.
  * 6 Dec 2026: {n_dec6} photos over the middle and south of the region (iPhone 17 Pro), filling gaps in coverage.
* Labels come from the photo's EXIF GPS. The compass heading (`heading_deg`) and the phone's own
  horizontal-accuracy estimate (`gps_error_m`) are included.
* Video frames (config `video_frames`): {n_clips} clips from 3 Dec 2026, {t0}-{t1} local time (daylight,
  dusk and night). At each spot the collector stands still and pans 360 degrees. Each clip has one
  location fix (QuickTime `ISO6709`, about 5 m), used for all its frames. The sharpest frame of every 2 s
  is kept, center-cropped to 3:4 like the photos. 2 clips with GPS accuracy worse than 50 m were removed.

## Image format
Images are JPEGs with a long side of 1008 px, stored **as the iPhone writes them: landscape pixels plus EXIF
Orientation = 6** (the same format as the course's toy data). Apply the EXIF orientation to view them
upright, e.g. `PIL.ImageOps.exif_transpose(img)`. Code that ignores EXIF, such as the course baseline,
sees every image rotated the same way, consistently across splits.

## Cleaning
{cleaning}

## Label audit (Latitude / Longitude)
Phone GPS sometimes fails silently: a stale fix from minutes earlier, or a whole capture point that jumps
60 m and back, while the phone still reports a normal accuracy. We audited every label with walking
feasibility (consecutive photos of one collector must be reachable at 1.5 m/s plus 15 m slack) and
cross-session visual agreement (place-recognition descriptors), and moved {n_rep} photos ({rep_sources}; {n_rep_cp}
capture points, median move {med_move:.0f} m) to the time-interpolated position of their trajectory. Manual check of
the 38 November repairs: 29 confirmed, 0 wrong, 9 undecidable. Independent check with the 5 Dec photos:
for all 33 repaired photos with a new photo of the same scene, the new photo's GPS is closer to the
repaired label (median 3 m vs 75 m). `Latitude` / `Longitude` are the audited labels; the phone's original
fix is kept in `Latitude_gps` / `Longitude_gps`.

## Splits
Photos are grouped into *capture points* (consecutive photos of one collector taken less than 6 s apart)
and whole capture points are assigned to a split, so the views of one spot never appear in two splits
(a per-photo random split would leak near-identical views and understate the error by about 12 %).

## Columns
`file_name`, `Latitude`, `Longitude` (degrees, WGS84, audited), `Latitude_gps`, `Longitude_gps` (phone fix as
recorded), `label_repaired`, `repair_moved_m`, `heading_deg` (camera compass heading), `gps_error_m` (phone's
horizontal accuracy estimate), `source` (collection session), `device`, `capture_point` (group id),
`datetime` (local capture time). Video frames also have `video_clip` and `video_t_s` (seconds into the clip);
their `heading_deg` is empty.

## Loading
```python
from datasets import load_dataset
photos = load_dataset("AMXium/img2gps_ladybugs")                  # train / validation / test
frames = load_dataset("AMXium/img2gps_ladybugs", "video_frames")  # 3 Dec video frames
```
The course baseline can train on a split folder directly: its `prepare_data` reads `metadata.csv`
(`file_name`, `Latitude`, `Longitude`).
"""


def to_sideways_exif6(upright: Image.Image) -> tuple[Image.Image, bytes]:
    """Store an upright image the way an iPhone does: pixels turned 90 deg counter-clockwise + Orientation 6."""
    exif = Image.Exif()
    exif[0x0112] = 6
    return upright.transpose(Image.Transpose.ROTATE_90), exif.tobytes()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="data")
    ap.add_argument("--csv", default="all_supp2_repaired.csv", help="labels (audited) for all photos")
    ap.add_argument("--extra", default="data_dec5:supp,data_dec6:supp2",
                    help="clean_and_split outputs of later batches, as <folder>:<split label in --csv>")
    ap.add_argument("--video", default="video_frames.csv", help="'' = no video config")
    ap.add_argument("--out", default="data/hf_dataset")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality for the re-encoded video frames")
    args = ap.parse_args()

    data, out = Path(args.data), Path(args.out)
    if out.exists():
        raise SystemExit(f"{out} exists; move it away first")
    df = pd.read_csv(data / args.csv)
    df = df[df.source != "starter"].copy()  # course data, not ours

    extra = [(Path(x.split(":")[0]), x.split(":")[1]) for x in args.extra.split(",") if x]
    for folder, label in extra:
        sp = pd.concat([pd.read_csv(folder / f"{s}.csv").assign(dsplit=s) for s in SPLITS])
        df = df.merge(sp[["file_name", "dsplit"]], on="file_name", how="left")
        df.loc[df.split == label, "split"] = df.loc[df.split == label, "dsplit"]
        df = df.drop(columns="dsplit")
    assert df.split.isin(list(SPLITS)).all(), df.split.value_counts()

    dev = pd.concat([pd.read_csv(f / "metadata_clean.csv")[["image_path", "device"]]
                     for f in [data] + [folder for folder, _ in extra]])
    df = df.merge(dev.rename(columns={"image_path": "file_name"}), on="file_name", how="left")
    moved = np.hypot((df.Latitude - df.Latitude_gps) * M_PER_DEG_LAT, (df.Longitude - df.Longitude_gps) * M_PER_DEG_LON)
    df["repair_moved_m"] = np.where(df.label_repaired, moved.round(1), 0.0)

    split_rows = []
    for split, hf in SPLITS.items():
        part = df[df.split == split]
        sdir = out / hf
        sdir.mkdir(parents=True)
        rows = []
        for r in part.itertuples():
            src = data / r.file_name
            name = f"{Path(r.file_name).parent.name}__{Path(r.file_name).stem}.jpg"
            shutil.copyfile(src, sdir / name)  # byte for byte: landscape pixels + EXIF Orientation 6
            rows.append({"file_name": name, "Latitude": r.Latitude, "Longitude": r.Longitude,
                         "Latitude_gps": r.Latitude_gps, "Longitude_gps": r.Longitude_gps,
                         "label_repaired": bool(r.label_repaired), "repair_moved_m": r.repair_moved_m,
                         "heading_deg": r.heading_deg, "gps_error_m": r.gps_error_m, "source": r.source,
                         "device": r.device, "capture_point": int(r.group), "datetime": r.datetime})
        pd.DataFrame(rows).to_csv(sdir / "metadata.csv", index=False)
        split_rows.append(f"| default | {hf} | {len(part)} | {part.group.nunique()} |")
        print(f"{hf}: {len(part)} photos ({(part.source == 'supplement').sum()} from 5 Dec, "
              f"{(part.source == 'supplement2').sum()} from 6 Dec), "
              f"{int(part.label_repaired.sum())} repaired labels")

    n_frames = n_clips = 0
    t0 = t1 = ""
    if args.video:
        vf = pd.read_csv(data / args.video)
        vdir = out / "video"
        vdir.mkdir()
        first_cp = int(df.group.max()) + 1
        clip_id = {c: first_cp + k for k, c in enumerate(sorted(vf["clip"].unique()))}
        rows = []
        for r in vf.itertuples():
            name = f"video__{Path(r.file_name).stem}.jpg"
            with Image.open(data / r.file_name) as im:
                upright = im.convert("RGB")
            stored, exif = to_sideways_exif6(upright)
            stored.save(vdir / name, "JPEG", quality=args.quality, exif=exif)
            rows.append({"file_name": name, "Latitude": r.Latitude, "Longitude": r.Longitude,
                         "heading_deg": None, "gps_error_m": r.gps_error_m, "source": "video",
                         "device": r.device, "capture_point": clip_id[r.clip], "datetime": r.datetime,
                         "video_clip": r.clip, "video_t_s": r.t_s})
        pd.DataFrame(rows).to_csv(vdir / "metadata.csv", index=False)
        # the stored frames must come back upright when the EXIF orientation is applied
        with Image.open(vdir / rows[0]["file_name"]) as chk, Image.open(data / vf.file_name.iloc[0]) as ref:
            back = ImageOps.exif_transpose(chk)
            assert back.size == ref.size and chk.size == ref.size[::-1], (back.size, chk.size, ref.size)
        n_frames, n_clips = len(vf), vf["clip"].nunique()
        t0, t1 = str(vf.datetime.min())[11:16], str(vf.datetime.max())[11:16]
        print(f"video: {n_frames} frames from {n_clips} clips")

    summary = json.loads((data / "dataset_summary.json").read_text())
    dropped = summary.get("dropped", {})
    cleaning = (f"16-17 Nov: {summary['raw_images'] - 10} raw photos, {summary['kept_images'] - 10} kept. Removed: "
                + (", ".join(f"{v} with {k.replace('_', ' ')} above {summary['settings']['max_gps_error']:.0f} m"
                             for k, v in dropped.items()) or "none")
                + ". Also removed when present: unreadable files, photos without GPS, byte-identical duplicates (md5), "
                  "photos outside the region.")
    for folder, _ in extra:
        sm = json.loads((folder / "dataset_summary.json").read_text())
        dr = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in sm.get("dropped", {}).items()) or "none"
        cleaning += f" {', '.join(sm['capture_dates'])}: {sm['raw_images']} raw photos, {sm['kept_images']} kept (removed: {dr})."
    rep = df[df.label_repaired]
    (out / "README.md").write_text(CARD.format(
        split_rows="\n".join(split_rows), n_frames=n_frames, n_clips=n_clips, t0=t0, t1=t1,
        n_nov=int((~df.source.isin(["supplement", "supplement2"])).sum()), n_dec5=int((df.source == "supplement").sum()),
        n_dec6=int((df.source == "supplement2").sum()), cleaning=cleaning, n_rep=len(rep), n_rep_cp=rep.group.nunique(),
        rep_sources=", ".join(f"{v} from {'6 Dec' if k == 'supplement2' else '5 Dec' if k == 'supplement' else 'collector ' + str(k) + ' in Nov'}"
                              for k, v in rep.source.value_counts().items()),
        med_move=rep.repair_moved_m.median()))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
