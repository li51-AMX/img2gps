# CIS 5190 Project A — Image2GPS (basic components)

Predict the GPS location (latitude, longitude) of a photo taken on Penn's campus between 33rd & Walnut
and 34th & Spruce. Leaderboard metric: mean Haversine distance in metres (lower is better).

```
REAL_project/
├── submission/            <- what goes to the leaderboard: orientation fix + nearest-neighbour retrieval over
│                             our photos with the MegaLoc place-recognition descriptor (section 7, Dec 4)
├── submission_ensemble/   <- MegaLoc + BoQ descriptors averaged (713 MB): best on every check, ~1 m
├── submission_ensemble_dec6/  <- candidate (section 10): the same + the 703 photos of 6 Dec (2,454 photos), not uploaded
├── submission_ensemble_dec5/  <- ON THE LEADERBOARD (9.7 m, 5 Dec): ensemble, gallery = older photos with repaired labels + the 5 Dec
│                             photos (1,751 photos; section 9)
├── submission_ensemble_repaired/  <- the same with repaired GPS labels in the gallery (section 8; not uploaded)
├── submission_boq/        <- same with the BoQ descriptor (232 MB instead of 487 MB; backup if upload size matters)
├── submission_v4_video/   <- previous version: orientation fix + (ConvNeXt-T regression on photos + video
│                             frames, DINOv2 retrieval over our photos)
├── submission_v3_photos_only/  <- older: same as v4, regression trained on photos only
├── submission_v2_orient/  <- older: orientation fix + ConvNeXt-T regression
├── submission_v1_own_data/  <- first version: ConvNeXt-T regression only
├── submission_f3_past_cohort_data_DO_NOT_SUBMIT/  <- trained on earlier cohorts' data: NOT allowed (section 6)
│   ├── model.py           Model / get_model(), predict(batch) -> [[lat, lon], ...]
│   ├── preprocess.py      prepare_data(csv) -> (X uint8 [N,3,224,224], y [N,2])
│   └── model.pth          trained weights (state_dict of Model.model)
├── scripts/
│   ├── build_dataset.py   HEIC/JPG -> uniform JPEG store + EXIF metadata (GPS, heading, GPS error, time)
│   ├── clean_and_split.py cleaning rules + capture-point grouped train/val/test split + figures
│   ├── extract_video_frames.py  our .MOV clips -> sharpest frame every 2 s, labelled with the clip's GPS
│   ├── run_experiments.sh all experiments in this README (references, ablation ladder, backbones)
│   ├── build_gallery.py   retrieval gallery: descriptors (DINOv2 / MegaLoc / BoQ) + positions of our photos
│   ├── convert_vpr_weights.py  MegaLoc / BoQ released weights -> our key layout (data_download/pretrained)
│   ├── eval_retrieval.py  offline kNN evaluation of a retrieval descriptor (train gallery, k/tau chosen on val)
│   ├── train_orient.py    orientation classifier (0/90/180/270) that turns rotated photos upright
│   ├── make_rotated_eval.py  randomly rotated copies of val/test/starter for checking a submission
│   ├── error_analysis.py  per-image errors vs coverage / collector / heading, error map, worst photos
│   ├── audit_gps_labels.py  exploratory (section 8): find + repair wrong GPS labels (walking feasibility +
│   │                         visual matches across sessions) -> data/label_audit.csv, repaired galleries
│   ├── eval_label_repair.py  section 8 evaluation: recorded vs repaired labels, ablations, sensitivity
│   ├── eval_new_photos.py  section 9: the 5 Dec photos as independent test, repair check, gallery update
│   ├── eval_supp2.py       section 10: the 6 Dec photos as independent test; does adding them help on other days
│   ├── import_hf.py       public Img2GPS datasets from Hugging Face -> data/images/hf + data/hf_meta
│   ├── merge_hf.py        region / orientation / video-frame filters + dedupe -> data/ext_*.csv
│   ├── summarize_results.py  experiments/results.csv -> experiments/RESULTS.md
│   ├── check_dataset_baseline.py  section 5: the course baseline trained on a dataset export vs the toy data
│   ├── demo_predict.py     the leaderboard package on a few unseen photos: predictions, matches, figure (video demo)
│   └── export_hf_dataset.py  Hugging Face imagefolder export (data/hf_dataset), v2 of 6 Dec
├── HANDOFF.md             short guide for teammates: setup, evaluation protocol, rules, next ideas
├── THIRD_PARTY_LICENSES.txt  MegaLoc / BoQ (MIT), DINOv2 (Apache-2.0) weights shipped in model.pth
├── train.py               training (imports submission/model.py + preprocess.py -> identical code paths)
├── evaluate.py            evaluation through the course evaluator's own loading code (+ timing)
├── common.py              Haversine + metric summaries
├── data/                  generated: images/, *.csv splits, dataset_summary.json, figures/
├── experiments/           generated: one folder per run, results.csv, RESULTS.md
└── Proj A Template 2/     course template, evaluator, baseline (unchanged; not in the repository)
```

## What this repository leaves out

GitHub cannot hold the large files. The repository has the code, the documentation, every CSV of labels and
splits, the figures and the small run records (configs, metrics, logs, saved predictions). Not included:

* `model.pth` of every package and all other weights and descriptor caches (`*.pth`, `*.pt`). Rebuild them
  with `scripts/convert_vpr_weights.py`, `scripts/train_orient.py`, `scripts/build_gallery.py` and
  `scripts/make_submission.py` (commands in Reproduce and section 9).
* The photos (`data/images/`, 1.1 GB) and the exported dataset (`data/hf_dataset/`). The dataset is on Hugging
  Face (https://huggingface.co/datasets/AMXium/img2gps_ladybugs); the raw HEIC photos and videos are on the team's Drive (`data_download/*_SOURCE.txt`).
* The pretrained MegaLoc, BoQ and DINOv2 weights (`data_download/pretrained/`): the authors' releases, see
  `THIRD_PARTY_LICENSES.txt`.
* `Proj A Template 2/` (course template, evaluator, baseline and toy photos) and the course handout: course
  material, not ours to redistribute. Put the course's folder next to `scripts/` to run the evaluator and
  `scripts/check_dataset_baseline.py`.

## Setup

```bash
python3 -m venv .venv
.venv/bin/pip install "torch==2.9.1" torchvision pandas scikit-learn pillow pillow-heif matplotlib tabulate certifi gdown
# MacPorts/python.org Python may need this to download ImageNet weights:
export SSL_CERT_FILE=$(.venv/bin/python -c "import certifi; print(certifi.where())")
```

## Reproduce

```bash
# 1. data (raw HEIC photos in data_download/Dataset/<collector>/ -- deleted locally to save disk, re-download
#    from the team Drive first; see data_download/DATASET_SOURCE.txt. Steps 2+ only need data/)
.venv/bin/python -I scripts/build_dataset.py --raw data_download/Dataset --starter "Proj A Template 2/train" --out data
.venv/bin/python -I scripts/clean_and_split.py --data data
# 1b. video frames (our .MOV clips in data_download/Dataset_video/, section 1)
.venv/bin/python -I scripts/extract_video_frames.py --raw data_download/Dataset_video --out data --fps 0.5
# 2. experiments (references, ablation ladder x3 seeds, leakage check, backbones)
scripts/run_experiments.sh
.venv/bin/python -I scripts/predict_runs.py --runs C3_convnext_tiny --csv data/test.csv data/external.csv
.venv/bin/python -I scripts/summarize_results.py && .venv/bin/python -I scripts/plot_results.py ...
# 3. submission (section 7, Dec 4): orientation net on photos + frames, MegaLoc retrieval over all photos
#    weights: MegaLoc model.safetensors (huggingface.co/gberton/MegaLoc), BoQ dinov2_12288.pth
#    (github.com/amaralibey/Bag-of-Queries releases) -> data_download/pretrained/
.venv/bin/python -I scripts/convert_vpr_weights.py --megaloc <model.safetensors> --boq <dinov2_12288.pth>
.venv/bin/python -I scripts/train_orient.py --name O4_orient_all_video --train-csv all.csv,video_frames.csv \
    --val-csv "" --extra-eval "" --device mps
.venv/bin/python -I scripts/build_gallery.py --name G4_megaloc_all --csv all.csv --arch megaloc
.venv/bin/python -I scripts/make_submission.py --retrieval G4_megaloc_all --orient O4_orient_all_video \
    --retrieval-k 1 --retrieval-tau 0.005 --out submission
.venv/bin/python -I scripts/build_gallery.py --name G5_boq_all --csv all.csv --arch boq
.venv/bin/python -I scripts/make_submission.py --retrieval G5_boq_all --orient O4_orient_all_video \
    --retrieval-k 5 --retrieval-tau 0.01 --out submission_boq
.venv/bin/python -I scripts/make_submission.py --retrieval G4_megaloc_all,G5_boq_all --orient O4_orient_all_video \
    --retrieval-k 5 --retrieval-tau 0.02 --out submission_ensemble
.venv/bin/python -I scripts/eval_retrieval.py --arch megaloc    # retrieval-only table of section 7 (also boq, dinov2_vitb14)
# 3d. section 7 held-out checks: same with galleries of the train split only (G4_megaloc_train, G5_boq_train),
#     orientation net O3_orient_video (train.csv,video_train.csv; --extra-eval video_test.csv), evaluate.py
# (previous version, submission_v4_video: regression + DINOv2 retrieval, w = 0.5)
.venv/bin/python -I train.py --name F4_convnext_tiny_all_video --arch convnext_tiny --epochs 15 \
    --train-csv all.csv,video_frames.csv --val-csv "" --exif-transpose
.venv/bin/python -I scripts/train_orient.py --name O1_orient --train-csv train.csv --val-csv val.csv
.venv/bin/python -I scripts/build_gallery.py --name G2_vitb_all --csv all.csv   # needs data_download/pretrained/dinov2_vitb14_pretrain.pth
.venv/bin/python -I scripts/make_submission.py --runs F4_convnext_tiny_all_video --orient O1_orient --retrieval G2_vitb_all --out submission_v4_video
# 3c. section 7: videos -- train split + video_train, galleries with/without frames
.venv/bin/python -I train.py --name V1_convnext_tiny_video --arch convnext_tiny --epochs 15 \
    --train-csv train.csv,video_train.csv --test-csv test.csv --exif-transpose
.venv/bin/python -I scripts/build_gallery.py --name G3_vitb_train_video --csv train.csv,video_train.csv
# 3a. section 7: rotated check sets, leave-one-collector-out, error analysis, DINOv2
.venv/bin/python -I scripts/make_rotated_eval.py --csv val test external --out data/rot_eval
experiments/run_loco.sh && .venv/bin/python -I scripts/error_analysis.py --loco LOCO_c1 LOCO_clara LOCO_internal
.venv/bin/python -I scripts/error_analysis.py --run C3_convnext_tiny
# 3b. WITHDRAWN (course policy forbids reusing earlier cohorts' data, section 6) -- record only
.venv/bin/python -I scripts/import_hf.py maxstiles/Img2GPS CIS-5190-CIA/Training_images ...   # list in section 6
.venv/bin/python -I scripts/merge_hf.py
.venv/bin/python -I train.py --name X1_convnext_tiny_ext --arch convnext_tiny --train-csv train.csv,ext_train.csv \
    --test-csv test.csv --epochs 6 --warmup-epochs 0.3 --amp --workers 3
.venv/bin/python -I train.py --name F3_convnext_tiny_all_ext --arch convnext_tiny --train-csv all.csv,ext_hf.csv \
    --val-csv "" --epochs 6 --warmup-epochs 0.3 --amp --workers 3
.venv/bin/python -I scripts/make_submission.py --runs F3_convnext_tiny_all_ext --out submission_f3_past_cohort_data_DO_NOT_SUBMIT
# 4. local leaderboard check (CPU, like the backend)
.venv/bin/python -I "Proj A Template 2/eval_project_a.py" --model submission/model.py \
    --preprocess submission/preprocess.py --weights submission/model.pth --csv data/test.csv
```


## 1. Data collection and cleaning

| | |
|---|---|
| Raw photos | 1,475 HEIC from 3 collection sessions (`1`, `Clara project`, `internal paths`), 4 iPhone models, 16–17 Nov 2026 + 10 course starter JPEGs |
| Labels | EXIF GPS (lat/lon); also kept: compass heading, iPhone horizontal-accuracy estimate, capture time |
| Format | converted to JPEG (long side 1008 px) **in the same on-disk format as the backend's iPhone JPEGs**: landscape pixels + EXIF Orientation=6 |
| Cleaning | unreadable / no GPS / duplicate (md5) / outside region / GPS error > 50 m → removed **3** (all GPS error 51–80 m) |
| Final | **1,482** images, 169 capture points, region ≈ 214 m (E–W) × 259 m (N–S) |

**Capture-point grouped split (70/15/15).** The protocol takes ~8 photos while rotating at one spot, so
a per-image random split leaks near-identical views into validation. Consecutive photos of one collector
less than 6 s apart form one capture point (within-spot shots are 1–4 s apart, walking to the next spot
takes ≥ 8 s; GPS is *not* used because it jitters 10–30 m while standing still). Whole capture points go
to train / val / test, stratified by collector:

| split | images | capture points |
|---|---|---|
| train | 1,031 | 115 |
| val | 217 | 25 |
| test | 224 | 26 |
| external (course starter photos, 2024, iPhone 13) | 10 | 3 |

The 10 starter photos are kept out of all three splits as a tiny *external* check set: a different
photographer, phone and season, i.e. the only sample of the hidden-test distribution we have. They are
added back for the final model. Figures: `data/figures/map_splits.png`, `gps_error_hist.png`.

**Leakage check.** With the identical recipe, a per-image random split of the same train+val pool reports
**30.5 m** val error vs **34.7 m** with the grouped split: 105 of 108 val capture points also appear in
train. A naive split would understate the error by ~12 %.

**Videos (3 Dec 2026, second collection round).** Section 7 showed that the main limitation is that each
spot was photographed by one person at one time. A second round therefore re-covered the region on a
different day, as 91 iPhone 17 clips (15:30–17:30, i.e. daylight, dusk and night; 12–82 s, 1080p): at
each spot the collector stands still and pans 360°. `scripts/extract_video_frames.py`:

| | |
|---|---|
| Label | one location fix per clip (QuickTime `ISO6709`, 4 decimals ≈ ±5 m; small next to the 10–30 m GPS jitter of the photos) for all its frames |
| Cleaning | clip-level GPS accuracy > 50 m → removed **2** (52, 63 m) → 89 clips at 71 distinct locations |
| Frames | sharpest frame (variance of the Laplacian) in every 2 s window → **2,117** frames; center-cropped to 3:4 like the photos (so the 224×224 squash distorts them the same way), long side 1008 px, upright, no EXIF |
| Split for evaluation only | whole 40 m grid cells of clips → `video_test` (18 clips, 409 frames); clips < 20 m from a held-out clip → `buffer` (16 clips, 287 frames, not used in that experiment); rest → `video_train` (55 clips, 1,421 frames). Photo val/test are unchanged. The final model uses every frame (`video_frames.csv`). |

`video_test` is a cross-time check: same day as `video_train` but other spots, and a different day
than every photo. Raw clips were deleted locally after extraction (6.1 GB; the originals stay in the
team's Drive folder, metadata of each clip in `data/video_clips.csv`).

## 2. Model design (iterative)

All runs share `submission/preprocess.py` and `submission/model.py`, so training and leaderboard
inference execute identical code. Ablation ladder (ResNet-18, one change per step, **3 seeds, val mean ± std**):

| step | change | val mean (m) | val median (m) | val p90 (m) |
|---|---|---|---|---|
| A1 | course baseline recipe retrained on our data (sideways images, lat/lon z-score, MSE, Adam 1e-3, StepLR, 2 epochs) | 55.5 ± 4.7 | 51.2 | 100.8 |
| A2 | + EXIF orientation applied (upright images) | 52.5 ± 3.2 | 47.4 | 94.1 |
| A3 | + AdamW (backbone 3e-4, head ×10), warmup + cosine, 15 epochs, dropout, grad clip | 36.8 ± 0.8 | 31.8 | 69.8 |
| A4 | + metric target (metres E/N, shared scale) + Euclidean-distance loss (= the leaderboard metric) | 36.2 ± 1.0 | 30.3 | 70.6 |
| A5 | + light augmentation (aspect-aware random resized crop, colour jitter; **no horizontal flip**) | 33.9 ± 0.6 | 28.2 | 65.2 |
| A6 | + strong augmentation (+ rotation ±6°, blur, grayscale, random erasing) | 34.7 ± 1.3 | 29.3 | 63.9 |

Backbones with the full recipe (strong aug, 20 epochs, 1 seed):

| backbone | params | val mean (m) | val median (m) | val p90 (m) | CPU ms/img (M4) |
|---|---|---|---|---|---|
| ResNet-50 | 23.5 M | 26.1 | 19.5 | 53.1 | – |
| EfficientNet-B0 | 4.0 M | 25.1 | 18.9 | 49.4 | – |
| **ConvNeXt-Tiny** | 27.8 M | **21.7** | **14.8** | 53.1 | **49** |
| EfficientNet-V2-S | 20.2 M | 21.2 | 17.1 | 42.6 | 123 |
| Swin-T | 27.5 M | 23.8 | 16.7 | 45.8 | – |
| ensemble ConvNeXt-T + EffNet-V2-S | 48 M | 20.3 | 14.5 | 45.3 | 176 |

**Selection.** ConvNeXt-Tiny and EfficientNet-V2-S tie on val (within single-seed noise); ConvNeXt is
2.5× faster on CPU. The ensemble is ~1 m better but 3.6× slower than ConvNeXt alone, and the backend is
CPU-only with a hard 7-minute limit and an unknown test-set size, so the **primary submission is
ConvNeXt-Tiny**. The ensemble is built as an alternative (`submission_ensemble/`).

## 3. Evaluation

Metric: mean Haversine distance (leaderboard), plus median, p90 and % within 25 m. Model selection uses
val only; the test split was scored once at the end.

| model (trained on train split) | test mean (m) | test median (m) | ≤ 25 m | external mean (m) |
|---|---|---|---|---|
| R0 constant (train mean) | 85.5 | 79.7 | 6 % | 80.9 |
| R1 course baseline weights (as provided) | 99.3 | 91.7 | 7 % | 49.4 * |
| A1 course baseline recipe retrained (3 seeds) | 53.2 ± 6.2 | – | – | – |
| **ConvNeXt-Tiny (ours)** | **18.1** | **13.9** | **79 %** | 48.2 |
| ensemble ConvNeXt-T + EffNet-V2-S | 16.7 | 12.2 | 84 % | 52.1 |

\* the course baseline was most likely trained on the staff photos the external set comes from.

**Distribution-shift warning.** On the 10 external photos (Sept 2024: full summer foliage and a temporary
construction trailer) every model lands at 48–65 m, against 17–23 m in distribution. Facade views are fine
(10–35 m); views dominated by trees or the trailer fail (63–105 m). Only 3 capture points, so it is noisy,
but it points at seasonal/temporal robustness as the main risk for the hidden test set and a natural
exploratory direction.

Figures in `experiments/figures/`: `ablation.png`, `curves.png`, `error_cdf.png`, `error_map.png`.
Full tables: `experiments/RESULTS.md`.

## 4. Submission

`submission/` = `model.py` + `preprocess.py` + `model.pth` (487 MB), two parts (section 7, Dec 4):

1. orientation classifier (MobileNetV3-Small, run `O4_orient_all_video`, trained on all photos + video
   frames) that turns rotated photos upright;
2. retrieval: the frozen **MegaLoc** place-recognition network (DINOv2 ViT-B/14 + optimal-transport
   aggregation, 8448-d; authors' MIT-licensed weights, stored in fp16, re-implemented in plain PyTorch in
   `model.py`) + a gallery of the descriptors and positions of the 1,482 labelled photos (`G4_megaloc_all`:
   our 1,472 photos + the 10 course starter photos; frames in the gallery hurt cross-day accuracy,
   section 7). The input (224×224) is upsampled to 322×322 inside the network; prediction = position of
   the nearest gallery photo (k = 1, chosen on val).

No regressor: with a place-recognition descriptor, blending in the ConvNeXt regression only made the
cross-day checks worse (section 7). Report the numbers of the same pipeline with a gallery of the train
split only (val 9.9 m, test 12.0 m, video_test 16.1 m, starter 21.2 m). `submission_boq/` = the same
with the BoQ descriptor (232 MB; k = 5, tau = 0.01; val 9.6, test 11.0, video_test 16.4, starter 23.4 m).
Earlier versions: `submission_v4_video/` (orientation + ConvNeXt-T regression on photos + frames, averaged
with DINOv2 retrieval), `submission_v3_photos_only/` (same, regression on photos only),
`submission_v2_orient/`, `submission_v1_own_data/`. The model trained with earlier cohorts' data (F3) was
withdrawn after the course announced that datasets from previous semesters must not be reused; it is
kept, for the record only, in `submission_f3_past_cohort_data_DO_NOT_SUBMIT/`.

* `prepare_data` returns uint8 `[N,3,224,224]` (upright, squashed to 224×224), one per CSV row, never
  filtered; unreadable files become a black image instead of crashing.
* `Model()` needs no arguments and downloads nothing (`weights=None`); checkpoint keys are
  `orient.net.*` / `retrieval.backbone.*` / `retrieval.gallery_*` (older versions also `members.0.*`);
  the course loader fills every tensor (checked by `scripts/make_submission.py`).
* `predict` returns raw-degree `[lat, lon]`; label-normalisation constants are hard-coded in `model.py`.
* Float16 weights (`make_submission.py --fp16`) halve the file size; tested: predictions move ≤ 0.35 m.

**Leaderboard history** (`img_val`, 120 images, mean Haversine metres; the leaderboard's "Successful
Submissions" panel; version mapping inferred from time stamps and inference speed):

| submitted (UTC) | version | leaderboard | backend inference |
|---|---|---|---|
| 2026-10-30 15:41 | first checkpoint submission (alias LuckyThree) | 63.4 m | 11 ms/img |
| 2026-11-30 16:37 | ConvNeXt-T regression on our photos | 42.3 m | 32 ms/img |
| 2026-12-01 02:12 | F3: + earlier cohorts' public data — **withdrawn** (section 6); still listed on the leaderboard, not our result | 8.3 m | 35 ms/img |
| 2026-12-03 20:11 | + orientation net | 44.7 m | 37 ms/img |
| 2026-12-04 03:30 | `submission_v4_video/`: regression on photos + video frames, averaged with DINOv2 retrieval | 36.6 m | 117 ms/img |
| 2026-12-04 05:56 | `submission/`: MegaLoc place-recognition retrieval over our photos | 17.6 m | 230 ms/img |
| 2026-12-05 23:35 | `submission_ensemble_dec5/`: MegaLoc + BoQ ensemble, 38 GPS labels repaired, + 269 photos of 5 Dec (section 9) | **9.7 m** | 444 ms/img |

The leaderboard score of the MegaLoc package (17.6 m) lies between our two cross-day checks of the same
package, `video_test` 13.0 m and the starter photos 21.2 m (train-split gallery), so these offline
checks are a usable proxy. The backend CPU is about 1.4× slower than our M4 (230 vs 169 ms/img).

The last step, 17.6 → 9.7 m, changes three things at once: the MegaLoc + BoQ ensemble, the label repair and the 5 Dec
photos (the intermediate packages were never uploaded, so the leaderboard cannot split the gain). Offline, on the
1,830 frames of 3 Dec, the ensemble alone gives 15.8 → 14.4 m, the repair 14.4 → 11.3 m and the new photos 11.3 → 11.3 m
overall (zone A 15.4 → 13.9 m). 9.7 m is better than every offline check of this package (video_test 12.2 m, staff
photos 18.8 m), so the hidden photos probably lie mostly where our photos are dense.

**Local backend check** (unmodified `Proj A Template 2/eval_project_a.py`, CPU only, Apple M4; "train-split
version" = same pipeline with the gallery / regressor built on the train split only):

| | `submission_ensemble/` (orient + MegaLoc & BoQ retrieval) | `submission/` (orient + MegaLoc retrieval) | `submission_boq/` (orient + BoQ retrieval) | `submission_v4_video/` (orient + regression on photos + frames + DINOv2 retrieval) | `submission_v3_photos_only/` |
|---|---|---|---|---|---|
| course loader | 666/666 tensors | 435/435 tensors | 476/476 tensors | 602/602 tensors | 602/602 tensors |
| model.pth | 713 MB | 487 MB | 232 MB | 294 MB | 294 MB |
| 500 images, end to end (1008×756 JPEGs) | 168 s (336 ms/img) | 85 s (169 ms/img) | 92 s (184 ms/img) | 58.8 s | 61.6 s |
| val / held-out test mean (train-split versions) | **9.4 / 10.9 m** | 9.9 / 12.0 m | 9.6 / 11.0 m | 18.9 / 15.9 m | 20.3 / 17.0 m |
| held-out test, randomly rotated | **10.9 m** | 12.0 m | 11.0 m | 15.8 m | 16.8 m |
| new-day video frames, other spots (`video_test`), train-split version | **15.1 m** | 16.1 m | 16.4 m | 39.1 m | 45.6 m |
| same, final package (gallery of all photos; frames never in the gallery) | **11.6 m** | 13.0 m | 12.0 m | — | — |
| course starter photos (upright), train-split version | **20.1 m** | 21.2 m | 23.4 m | 39.0 m | 34.6 m |

The leaderboard set has 120 images: ~20 s (MegaLoc) / ~40 s (ensemble) on an M4 CPU, so even a 5–10×
slower backend stays inside the 7-minute limit. Also checked: a hidden-test-style CSV (labels all 0,
`image_path`/`lat`/`lon` aliases, absolute paths) and a row with a missing file (warning + black image,
row kept) both return one prediction per row.

**What to upload to the leaderboard (updated 5 Dec, section 9):** the three files of `submission_ensemble_dec5/`
(`model.py`, `preprocess.py`, `model.pth`, 724 MB; not the `__pycache__` folder). If a file that large cannot be
uploaded: `submission/` (487 MB), then `submission_boq/` (232 MB). Those two still carry the labels as recorded.

## 5. Hugging Face dataset

`scripts/export_hf_dataset.py` writes `data/hf_dataset/` (re-exported 6 Dec, v2): an `imagefolder` dataset with a
dataset card and two configs.

| config / split | images | capture points |
|---|---|---|
| default / train | 1,704 (183 of 5 Dec, 490 of 6 Dec) | 223 |
| default / validation | 363 (43 of 5 Dec, 103 of 6 Dec) | 50 |
| default / test | 377 (43 of 5 Dec, 110 of 6 Dec) | 49 |
| video_frames / train | 2,117 frames | 89 clips |

* **Images are stored as the iPhone writes them**: the photos are copied byte for byte from `data/images/`
  (landscape pixels + EXIF Orientation = 6), the same format as the course's toy data. The video frames are
  stored the same way. v1 had baked the rotation into the pixels and removed the tag.
* **Labels are the audited ones** (section 8). The phone's fix stays in `Latitude_gps` / `Longitude_gps`, with
  `label_repaired` and `repair_moved_m`. 39 labels differ (train 30, validation 4, test 5): the 38 of section 8 and
  one 6 Dec photo (section 10).
* The 269 photos of 5 Dec and the 703 of 6 Dec are included, split by capture point (`data_dec5/`, `data_dec6/`
  `{train,val,test}.csv`). Re-exported 6 Dec evening with the 6 Dec photos; the baseline check below was run on
  the export of that afternoon (without them).
* The video frames are a separate config, so the default train split holds photos only.
* The course's 10 starter photos are not ours and are not exported.

**Why the storage format matters: a check with the course's own baseline.** The spec says staff check a
dataset by how the course baseline does on it. `scripts/check_dataset_baseline.py` trains the unmodified
`Proj A Template 2/tested baseline/` (ResNet-18, MSE, Adam 1e-3, 2 epochs as in the spec and 10 as in its
`train.py`; 3 seeds) and tests on photos stored like the toy data. The baseline ignores EXIF, so photos
exported upright are rotated relative to photos stored as the iPhone writes them.

Mean error in metres (mean over 3 seeds; ± = std):

| trained on | epochs | our Nov test split (224, audited labels) | course toy photos (10) |
|---|---|---|---|
| constant (training mean) | – | 88.0 | 65.9 |
| course toy data (10 photos) | 2 / 10 | 115.7 / 112.0 | – |
| v1 export (upright, recorded labels, frames in train) | 2 / 10 | 83.7 ± 10.8 / 70.6 ± 1.8 | 100.8 / 95.4 |
| **v2 export** (as stored, audited labels, + 5 Dec) | 2 / 10 | **57.9 ± 15.7 / 34.1 ± 1.1** | 76.3 / 88.7 |

* On a test spread over the region, the baseline trained on our data is far better than with the toy data
  (34 vs 112 m at 10 epochs) and the constant (88 m).
* v2 halves the error of v1 (70.6 → 34.1 m). Same photos only, as stored vs upright: 36.1 vs 70.7 m (10 epochs)
  and 57.2 vs 84.4 m (2 epochs) (`experiments/dataset_check/check1_format.csv`). The storage format is the
  main cause.
* On the toy photos (September 2024 foliage, another photographer and phone), no regression baseline beats
  the constant. This is the season shift of section 3. With 10 photos at 3 capture points the numbers are
  noisy (± 9–31 m between seeds). Our retrieval submission gets 18.8 m on them.
* The toy data is 10 photos at one spot, so a baseline trained on it predicts that spot. That is why the
  toy-trained baseline beats ours on the 5 Dec photos, which lie 54 m from that spot (61 vs 94–98 m,
  `check1_format.csv`), while on the region-wide test it is 111 m away.

**Final export (with the 5 and 6 Dec photos; 1,704 training photos)**, same check plus a test from another day: the
409 frames of 3 Dec at held-out spots (`video_test`, from the `video_frames` config, stored like the toy data).
Mean error in metres, 3 seeds (`experiments/dataset_check/check3_final.csv`):

| trained on | epochs | our test split (224) | 3 Dec video_test frames (409) | course toy photos (10) |
|---|---|---|---|---|
| constant (mean of our photos) | – | 85.3 | 124.7 | 78.6 |
| course toy data (10 photos) | 2 / 10 | 115.7 / 112.0 | 156.6 / 137.0 | – |
| **our final export** | 2 / 10 | **51.9 ± 3.9 / 32.8 ± 1.6** | **107.7 ± 10.2 / 101.6 ± 10.7** | **64.9 ± 10.6 / 75.8 ± 5.2** |

* Our data beats the toy data and the constant on every test set (on our test split by 60–70 % against the toy data).
* The 6 Dec photos help the baseline too: test split 34.1 → 32.8 m and toy photos 76.3 / 88.7 → 64.9 / 75.8 m
  (2 / 10 epochs), so the baseline now beats the constant on the staff's own photos.
* On another day (3 Dec frames, daylight to night) the baseline stays near 100 m: its short recipe (ResNet-18,
  MSE, no augmentation, 2–10 epochs) does not carry across days. Our own regression reached 39–45 m on these frames
  (section 7) and our retrieval model 12 m.

Records: `experiments/dataset_check/` (`check1_format.csv`: same photos as stored vs upright;
`check2_exports.csv`: the v1/v2 table; `check3_final.csv`: the final export). The old export script is not kept; v1 = upright pixels, recorded
labels, frames in train.

Upload with a team account:

```bash
.venv/bin/pip install -U huggingface_hub && huggingface-cli login
huggingface-cli upload AMXium/img2gps_ladybugs data/hf_dataset . --repo-type dataset
```

## 6. Pooling public datasets from earlier cohorts — WITHDRAWN

> **Not allowed.** In December 2026 the course announced that each team must collect its own unique
> dataset, that submitted datasets are hashed against other teams *including previous semesters*, and
> that datasets collected by earlier students must not be reused. Nothing in this section is used by
> `submission/` or by `data/hf_dataset/` (our 1,472 photos only; checked: no starter or external images).
> The section is kept only as a record of the experiment; `scripts/import_hf.py` / `merge_hf.py`, the
> pooled images (`data/images/hf/`) and `data/ext_*.csv` should be left out of the final code submission.

The same project has run since 2024 and many teams published their photos on Hugging Face. Pooling them
fixes the two weaknesses of our 1,482 photos: sparse coverage (115 training capture points) and a
single collection week (16–17 Nov 2026), which is what made the starter photos fail (48 m).

**Import** (`scripts/import_hf.py`): 26 public Img2GPS datasets (Dec 2024 – May 2026), downloaded shard by
shard, EXIF-transposed, stored as upright 512-px JPEGs (`data/images/hf/`, 4.1 GB). Not used: datasets
without coordinates, one named "…_unethical", one with an unexplained `validation_last_year` split.

Sources (Hugging Face dataset ids; cite them in the report):

| dataset | imported | kept after merge |
|---|---|---|
| `maxstiles/Img2GPS` | 16,935 | 16,667 |
| `tianyi-in-the-bush/penncampus_image2gps_larger_merged_cleaned` | 9,532 | 1,125 |
| `CIS-5190-CIA/Training_images` | 4,469 | 4,450 |
| `JX128/image2GPS_project_dataset_grouped` | 3,292 | 3,287 |
| `rwxyzgao/IMG2GPS_ALL` | 3,219 | 630 |
| `Willh96/image2gps_compressed_dataset` | 2,914 | 2,898 |
| `suhaoyu/Image2GPS` | 2,822 | 23 |
| `Xu1358/Image2GPS-Dataset` | 2,656 | 97 |
| `LarryD123/Image2GPS_combined` | 2,466 | 131 |
| `solemnwind/penn-engineering-img2gps` | 1,940 | 1,938 |
| `CIS-5190-CIA/Testing_images` | 1,916 | 1,914 |
| `mhedlund/CIS5190IMG2GPS` | 1,667 | 1,666 |
| `img2gpspenn/training_15` | 1,513 | 3 |
| `ryanzho/img2gps` | 1,115 | 1,112 |
| `Oelnesr1/Image2GPS-25` | 1,000 | 286 |
| `Sophieshi/Image2GPS_G13_v2` | 937 | 936 |
| `rantyw/image2gps` | 936 | 934 |
| `daihaoda/5190-img2gps` | 927 | 200 |
| `AnoushkaMenon/CIS519_Image2GPS` | 925 | 921 |
| `LarryD123/Image2GPS` | 910 | 1 |
| `AyanBhatia/img2gps5190group21` | 900 | 17 |
| `ZeHHH/img2gps` | 812 | 811 |
| `darrentweng/penn-image2gps` | 751 | 751 |
| `Wu52F/Image2GPS_dataset` | 584 | 584 |
| `img2gpspenn/validation_15` | 325 | 0 |
| `img2gpspenn/testing_15` | 324 | 2 |

**Merge** (`scripts/merge_hf.py`) — 65,787 rows → 41,384 images:

| rule | removed |
|---|---|
| outside the test region | 5 |
| landscape after EXIF transposition (sideways photos whose orientation tag was stripped) | 791 |
| 720×720 video frames of one dataset (often the walker's face, ~17 frames per label) | 8,373 |
| duplicates: dHash ≤ 4 bits apart and labels ≤ 25 m apart (repos re-upload each other) | 15,234 |

None of our own photos (or the course starter photos) occur in the pool (2 hash matches, `internal_paths/
IMG_7562` and `IMG_7570`, both checked visually: different scenes with similar brick paving). Two collections from other collectors with no
duplicates elsewhere (`darrentweng/penn-image2gps`, `Wu52F/Image2GPS_dataset`, spring 2026, 1,335 images)
are held out as **ext_val**: a "new photographer, new season" check set, the closest proxy we have for the
hidden test set.

**Result** (ConvNeXt-Tiny, same recipe, 6 epochs over train + 40,049 external images, bf16, 3.1 h on M4):

| model | val | test | ext_val (other collectors) | external (course starter) |
|---|---|---|---|---|
| C3: our train split only (20 epochs) | 21.7 | 18.1 | 61.6 | 48.2 |
| **X1: + public data** | **8.4** | **9.3** | **11.2** | **11.8** |

(mean Haversine metres; X1 test median 6.8 m, 96 % within 25 m; ext_val median 7.7 m, 90 % within 25 m.)
The in-distribution numbers halve, and the out-of-distribution ones drop 4–5×: the model trained on our
photos alone does not transfer to other photographers and seasons, the pooled one does. Validation error
per epoch: 20.4, 14.0, 12.2, 9.8, 8.8, 8.4 m.

## 7. Own data only: rotated photos, where the model fails, other backbones, place recognition (Dec 3–4)

**Rotated test photos.** The hidden test photos may be rotated. Checked with `scripts/make_rotated_eval.py`
(every image upright, then turned by a random multiple of 90°, saved without EXIF) and the unmodified
course evaluator:

| model (trained on the train split) | test, upright | test, randomly rotated | starter, upright / rotated |
|---|---|---|---|
| C3 ConvNeXt-T | 18.1 m | 41.2 m | 48.1 / 64.0 m |
| orientation fix + C3 | 18.1 m | **18.2 m** | 48.1 / **48.2 m** |

The fix is a MobileNetV3-Small 4-way classifier (`model.OrientNet`, 6 MB) trained self-supervised on our
upright photos: each image is turned by a random k × 90° (after small ±10° tilts) and the network predicts
k; `GeoEnsemble.upright` undoes the predicted turn. Accuracy: 100 % on val (217 photos × 4 rotations)
and on the 10 starter photos × 4. Cost: ~10 ms/img on CPU (500 images end to end: 31 s vs 25 s).

**Where the model fails** (`scripts/error_analysis.py`, `experiments/analysis/`):

* Leave-one-collector-out (train on two collectors, test on the third; ConvNeXt-T, C3 recipe):
  82 m (collector `1`), 101 m (`Clara project`), 55 m (`internal paths`), 79 m overall. Each collector
  covered different walkways: 138 of 166 capture points have no other collector within 15 m
  (`experiments/analysis/coverage_by_collector.png`). Even photos taken < 5 m from another collector's
  photos are off by 63 m on average: a spot photographed by one person at one time is not recognised
  when another person photographs it at another time.
* Within the grouped split (C3, val + test): error falls with the number of training capture points
  within 20 m (1–2: 25.4 m, 3–5: 21.6 m, ≥ 6: 15.5 m). Worst views: road / crosswalk views along the
  northern street, close-ups of hedges, paving and walls, building entrances
  (`experiments/analysis/C3_convnext_tiny/worst.png`).

**Other things tried on our data** (train split; seed noise ≈ ±1 m):

| run | val | test |
|---|---|---|
| C3 ConvNeXt-T (reference) | 21.7 | 18.1 |
| C6: + capture-point median labels | 21.9 | 18.9 |
| DINOv2 ViT-S/14 fine-tuned, lr 5e-5 / 1e-4 / 3e-4 (layer-wise lr decay, drop path 0.1) | 34.5 / 29.5 / 32.8 | 30.3 / 24.6 / 29.6 |
| frozen DINOv2 features, 10-NN retrieval (gallery = train) | 24.5 (median 10.4) | 24.4 (median 11.5) |
| C3 regression, replaced by 10-NN retrieval when the neighbours agree (threshold from val) | 18.4 | 16.7 |

DINOv2 (official weights, re-implemented in `model.py` because the backend has no timm) is an
excellent retrieval feature (median 9–10 m without any training) but fine-tuning it as a regressor on
1,000 photos underfits. Larger DINOv2 models retrieve better across collectors (frozen, 10-NN):

| retrieval backbone | CPU ms/img | test | same spot, other collector (median) | starter |
|---|---|---|---|---|
| ViT-S/14 (22M) | 48 | 24.4 | 35 m | 50.2 |
| ViT-B/14 (86M) | 55 | 20.6 | 26 m | 33.4 |
| ViT-L/14 (303M) | 170 | 20.4 | 24 m | 34.2 |

Averaging ConvNeXt regression with ViT-B retrieval improves every check without any tuned threshold
(val 21.7 → 20.3, test 18.1 → 17.0, starter 48.2 → 34.6, leave-one-collector-out 79.0 → 78.6 m) and is
what `submission/` uses. The leaderboard set has only 120 images, so the 7-minute limit leaves ~3 s
per image; this pipeline needs ~0.12 s on an M4 CPU. New photos can be added to the gallery without
retraining (`scripts/build_gallery.py`). None of these changes the main limitation: with every spot covered by one
person at one time, cross-collector error stays at 50–100 m. More data, with each walkway photographed
by several people at different times of day, is the lever.

**Second collection round: video frames (Dec 3).** The current model, trained on photos from 16–17 Nov,
is off by **36.6 m** (median 28.4 m) on the 2,117 new frames (daylight 34.5, dusk 37.8, night 39.8 m):
a realistic preview of photos taken by someone else on another day, between the in-distribution 17 m and
the leave-one-collector-out 79 m. Same recipe with the frames added (train split + `video_train`, 15
epochs, ConvNeXt-T; everything evaluated through the course evaluator):

| regression trained on | retrieval gallery | val | test | video_test | starter |
|---|---|---|---|---|---|
| photos (C3) | photos | 20.3 | 17.0 | 45.6 | 34.6 |
| photos (C3) | photos + frames | 19.3 | 16.7 | 47.8 | 36.7 |
| photos + frames (V1) | none | 18.9 | **14.9** | 43.4 | 54.9 |
| photos + frames (V1) | **photos** | 18.9 | 15.9 | **39.1** | 39.0 |
| photos + frames (V1) | photos + frames | **17.9** | 15.4 | 43.7 | 42.3 |
| ConvNeXt-S on photos (C7) | photos | 19.5 | 16.7 | — | 32.8 |

* The frames help the regressor: test 18.1 → 14.9 m and val 21.7 → 18.9 m (regression alone), and in the
  pipeline the new-day check `video_test` improves 45.6 → 39.1 m.
* Frames in the *gallery* hurt the cross-time checks (video_test, starter): a dusk or night query then
  retrieves dusk or night frames of other spots, matching lighting instead of place. The gallery keeps
  photos only.
* With the stronger regressor the in-distribution optimum of the retrieval weight moves down (val best at
  0.25), while the cross-time checks prefer 0.5–0.75 (mixing saved predictions; `w` = share of retrieval):
  `w` = 0 / 0.25 / 0.5 / 0.75 / 1 → val 18.9 / 18.3 / 18.9 / 20.3 / 22.9, video_test 43.4 / 40.1 / 39.1 /
  39.8 / 42.3, starter 54.9 / 46.2 / 39.0 / 35.0 / 35.8. The hidden test is cross-person, so `w` stays 0.5
  (the untuned default).
* Starter (10 photos, ±8 m standard error) is worse with V1 (39.0 vs 34.6): too few photos to call, but
  it is the one metric that went the wrong way.
* ConvNeXt-Small (C7, 49.5M parameters, same recipe, photos only) is ~0.5 m better than Tiny in the
  pipeline: within seed noise, at twice the training cost and 11 GB of memory on our 16 GB laptop, so the
  final model stays Tiny.

**How much more video would help (learning curve + coverage map, Dec 3).** Same recipe with half of the
`video_train` clips (27 of 55, chosen at random, seed 0: `data/video_train_half.csv`, run
`V1h_convnext_tiny_halfvideo`), retrieval part unchanged (gallery = train photos):

| video frames in training | 0 | 666 (27 clips) | 1,421 (55 clips) |
|---|---|---|---|
| video_test, pipeline (regression alone) | 45.6 (55.3) | 39.3 (42.8) | 39.1 (43.4) |
| photo val / test, pipeline | 20.3 / 17.0 | 20.2 / 16.7 | 18.9 / 15.9 |

* For spots the frames do not cover, the first half of one afternoon's clips gives the whole gain (45.6 → 39.3);
  doubling the clips from that same afternoon adds nothing (39.3 → 39.1). The gain comes from a new
  *condition* (another day and light, and video frames), not from more images of the same condition. More
  frames still help the spots they cover (photo val/test keep improving).
* Coverage (`data/figures/coverage_map.png`, walkways from OpenStreetMap): 91 % of the 1.6 km of walkway
  inside the test region has more than 10 training images within 12 m; the two gaps (~30 m each) are inner
  footways. The photo-only model's error on the 3 Dec frames is highest (40–60 m per 20 m cell) along
  the boundary streets (Walnut/34th corner, 33rd St, Spruce St), where coverage is dense: there, appearance
  changing between days is the problem, not missing locations. Across frames, error rises from 33 m (> 30
  images nearby) to 48–64 m (≤ 10 images nearby).
* So more data should come as new collection sessions (other days, times and people), not as a longer
  session on the same day. For reference, the withdrawn pooled-cohort model (section 6, dozens of sessions,
  40k images) reached 11 m on other collectors' photos.

**Place-recognition retrieval (Dec 4).** The cross-day failures above come from appearance changing between
days, and the generic DINOv2 retrieval feature matches lighting as much as place. Visual place recognition
(VPR) networks are trained for exactly this: same place, different day / season / time. We re-implemented
three recent ones in plain PyTorch (the backend has no timm and must not download anything), loaded the
authors' released weights as tensors only, and checked the port against the authors' own model code on
random inputs (MegaLoc: identical outputs; BoQ aggregation: max difference 6e-8):

* **MegaLoc** (Berton & Masone, "MegaLoc: One Retrieval to Place Them All", arXiv 2502.17237, 2025; MIT):
  DINOv2 ViT-B/14 + optimal-transport aggregation + linear projection, 8448-d, trained on several VPR datasets.
* **BoQ** (Ali-bey, Chaib-draa, Giguère, "BoQ: A Place is Worth a Bag of Learnable Queries", CVPR 2024; MIT):
  DINOv2 ViT-B/14 patch tokens + Bag-of-Queries aggregation, 12288-d, trained on GSV-Cities.
* **SALAD** (Izquierdo & Civera, "Optimal Transport Aggregation for Visual Place Recognition", CVPR 2024;
  GPL-3.0): DINOv2 ViT-B/14 + optimal-transport aggregation, 8448-d, GSV-Cities. Evaluated only, not shipped.

All are frozen; only our own photos go into the gallery, so the dataset is unchanged. The descriptors were
trained at 322×322; our 224×224 input is upsampled inside the network. Retrieval alone, gallery = train-split
photos (1,031), nearest-neighbour count k and softmax temperature chosen on val only:

| descriptor (input size) | k, tau | val | test | video_test (median) | starter |
|---|---|---|---|---|---|
| DINOv2 ViT-B/14 CLS + mean (224), previous | 10, 0.02 | 22.9 | 20.6 | 40.3 (27.4) | 35.8 |
| SALAD (322) | 3, 0.05 | 10.7 | 11.0 | 17.3 (11.1) | 26.3 |
| BoQ (224 / 322) | 3, 0.01 / 5, 0.01 | 9.3 / 9.6 | 12.4 / 11.0 | 18.9 / 16.4 (10.5) | 38.1 / 23.3 |
| MegaLoc (224 / 322) | 3, 0.05 / 1 | 9.9 / 9.9 | 10.7 / 12.0 | 18.2 / **15.4** (11.1) | 21.0 / **21.2** |
| MegaLoc + BoQ (322, mean similarity) | 5, 0.02 | 9.4 | 10.9 | 14.8 (10.9) | 20.2 |

(These retrieval-only numbers skip the orientation net; the end-to-end numbers are in section 4.)

* The new-day check falls from 40 m to 15–16 m and the starter photos (another season, another
  photographer) from 36 m to 21 m: the largest gain of the project, from the descriptor alone.
* Blending with the photos+frames regressor (MegaLoc, share of retrieval `w`): `w` = 0.5 / 0.7 / 0.8 / 0.9 / 1
  → val 12.2 / 10.4 / 9.8 / 9.6 / 9.9, video_test 26.6 / 20.8 / 18.4 / 16.5 / 15.4, starter 33.4 / 26.7 /
  24.2 / 22.3 / 21.2. The regressor no longer adds anything across days, so the submission is retrieval only.
* Video frames in the gallery still hurt across days (MegaLoc: video_test 15.4 → 22.5, starter 21.2 → 24.8)
  while helping the same-day photo test (12.0 → 10.2); the gallery stays photos only.
* MegaLoc's 8448×16640 projection holds most of its size; replacing it by a truncated SVD (rank 2048 keeps
  50 % of the energy) costs 1–10 m, so it is shipped whole (487 MB in fp16). BoQ is half the size and within
  noise of MegaLoc; it is the backup package.
* The ensemble of both is ~0.5–1 m better but would be ~720 MB and twice the CPU time; not shipped.
* **Orientation fix on video frames.** `O1_orient` (trained on photos) turned 42 of the 409 upright
  `video_test` frames (10 %) by a quarter turn; it is still 100 % on photos. Trained on photos + frames
  (`O3_orient_video`: 98 % over all four rotations of `video_test`, 100 % on val), the MegaLoc pipeline's
  video_test improves 18.0 → 16.1 m. The submission uses the same recipe on all photos + all frames
  (`O4_orient_all_video`).

**Where MegaLoc still fails, and targeted fixes tried (Dec 4).** Gallery = train photos, k = 1:

* Errors > 30 m are 5–9 % of queries but carry 25–34 % of the total error. Without them the mean is 7.8 (val),
  8.6 (test) and 11.3 m (video_test): close to GPS noise.
* They are recognition failures, not coverage gaps:
  * For 97–100 % of them a gallery photo lies within 15 m of the true position.
  * For 64–88 % such a photo is among the top-10 candidates.
  * Picking the best of the top 10 (oracle) would give val 6.1, test 6.3, video_test 8.2 m.
* Low confidence predicts them: in the lowest-similarity fifth the mean error is 22 m, against 10–12 m in
  the other fifths.
* They cluster on the boundary streets (`data/figures/megaloc_failures.png`). Most wrong matches lie
  30–100 m *along the same street* (looking down a long straight street, those points look alike):
  * 33rd St at Smith Walk / the bend: 20 of 114 queries wrong.
  * 34th & Spruce: 11 of 47.
  * 34th St east sidewalk, and Walnut St.
* Training-free fixes, each tuned on val, none better across days:

  | method | val | test | video_test | starter |
  |---|---|---|---|---|
  | k = 1 (submitted) | 9.8 | 12.0 | 15.3 | 21.1 |
  | alpha query expansion | 9.7 | 12.0 | 15.2 | 21.5 |
  | gallery descriptors averaged over same spot + heading (DBA) | 9.8 | 11.1 | 15.4 | 22.9 |
  | confidence-gated top-k averaging | 10.5 | 12.2 | 15.9 | 22.7 |
  | re-rank top-10 by SIFT + RANSAC inliers (224 px upsampled ×2) | 9.5 | 12.1 | 15.8 | 21.6 |
  | re-rank top-10 by MegaLoc local-feature matches + RANSAC | 9.5 | 11.1 | 16.1 | 24.3 |

* Region fine-tuning, stage 1 (stopped there). A small transform was trained on top of the frozen
  MegaLoc descriptors (cached), with NetVLAD-style weak supervision:
  * positive = the most similar gallery photo within 12 m;
  * hard negatives = the most similar photos more than 30 m away, i.e. the along-street confusions;
  * training queries = train photos (other collectors), optionally plus the 3 Dec `video_train` frames.

  Every variant got worse on other days (val-selected):

  | variant | val | test | video_test | starter |
  |---|---|---|---|---|
  | supervised whitening (PCA 1024), photos only | 10.0 | 11.2 | 17.1 | 24.1 |
  | supervised whitening (PCA 1024), photos + frames | 9.6 | 10.2 | 18.5 | 19.0 |
  | low-rank residual adapter (rank 128), photos only | 9.8 | 12.9 | 17.8 | 23.0 |
  | low-rank residual adapter (rank 128), photos + frames | 9.9 | 11.1 | 22.0 | 24.9 |

  Only the same-day test set improves, and the adapters are best after 10 steps, so they overfit at
  once. The supervision is noisy: GPS jitter of 10–30 m against 12 m / 30 m thresholds. Many along-street
  "negatives" also show the same buildings as the query. Deeper fine-tuning with the same signal was not
  attempted.
* More methods that use the fixed test region (everything precomputed on the gallery; parameters chosen
  on val; MegaLoc, gallery = train photos):

  | method | val | test | video_test | starter |
  |---|---|---|---|---|
  | k = 1 (submitted) | 9.8 | 12.0 | 15.3 | 21.1 |
  | confusability penalty (similarity to photos of *other* places, > 30 m) | 9.9 | 11.1 | 15.9 | 20.6 |
  | place-level evidence (mean of top similarities within 25 m) | 9.7 | 11.1 | 15.2 | 21.6 |
  | diffusion on the gallery kNN graph | 9.9 | 11.5 | 15.3 | 24.1 |
  | expected-distance minimiser (geometric median of top-5 posterior) | 9.8 | 11.9 | 15.2 | 21.7 |
  | batch-mean centring of query descriptors (file-order batches of 32) | 11.4 | 12.6 | 18.5 | 29.3 |
  | learned per-photo reliability bias (photos only) | 10.8 | 11.9 | 18.0 | 26.9 |
  | 30 m geocell logistic classifier as prior (photos only) | 9.8 | 12.2 | 15.4 | 21.4 |
  | + left / right 60 % crops (near-field facades) | 10.4 | 11.1 | 15.7 | 21.1 |
  | **MegaLoc + BoQ, mean similarity, k = 5, tau = 0.02** | **9.4** | **10.9** | **14.8** | **20.2** |

  Only the descriptor ensemble improves all four sets; it is packaged as `submission_ensemble/`.
* Frames in the gallery, a fairer test. The earlier test used queries from the same day as the added
  frames, which can attract them. Here the queries are 306 photos of 17 Nov near spots also shot on
  16 Nov, the gallery is the 16 Nov photos, and the 3 Dec frames are added to it, so there are three
  different days:
  * MegaLoc: 8.3 → 9.3 m.
  * BoQ: 8.9 → 8.2 m.
  * Frames alone as the gallery: 13.7 / 13.3 m.

  The frames neither help nor hurt clearly; the gallery stays photos only.
* Remaining levers, both targeted at these failures:
  * Photos of the hotspots on more days, with many views facing the facades (not along the street).
  * Fine-tuning the descriptor or a learned re-ranker on our region, with exactly these along-street
    confusions as hard negatives.

## 8. Exploratory component: auditing our GPS labels with place recognition (Dec 4)

**Question.** Every label in our dataset is the phone's GPS fix. How wrong are these labels, can the phone's own
accuracy estimate tell, and can we find and repair wrong labels automatically, with no hand labelling, from two
things we already have: the place-recognition model and the way the photos were taken (one collector walking
from capture point to capture point)? And how much of the error we blamed on the model is really label error?

**How we found it.** Section 7 blamed the gross errors on along-street confusions. A paired, coverage-matched
test pointed elsewhere. Each photo was queried twice (MegaLoc, k = 1), and kept only if both galleries have a
photo within 15 m of it:
* against the same collector's photos at other capture points: 10.4 m;
* against the other collectors' photos: 29.8 m, with 24 % of queries more than 25 m off.

The worst pairs show why (`data/figures/label_repair.png`, panel c). The model matched the same scene (compass
headings within 2-13 deg), but the two photos' labels were 40-74 m apart. Collector "1"'s timeline explains it
(panel b):
* Capture point 28 is labelled 60 m from capture point 27 and from the photo taken 3 s later. That is a GPS
  jump.
* On Walnut St, photos carry exactly the coordinates of a fix from about 2.5 minutes earlier, 70-110 m back
  along the walk. That is a stale fix.
* The iPhone reported 12-46 m accuracy for these photos.

**Method** (`scripts/audit_gps_labels.py`). It uses no hand labels and nothing from any test set.
1. **Sessions.** A session is the photos of one collector, phone and day, sorted by capture time.
2. **Walking feasibility.** Consecutive labels must be reachable on foot:
   |g_j - g_i| <= 15 m + 1.5 m/s * (t_j - t_i). The script keeps the feasible chain of photos with the largest
   total weight.
3. **Visual support.** Each photo's weight is max(0.05, 1 + support).
   * support = (confident matches from *other* sessions whose label is within 20 m) - (those farther than
     40 m).
   * A confident match has MegaLoc+BoQ cosine >= 0.35, compass headings within 45 deg, and is among the top 3.
   * So vision decides *which side* of a walking conflict is wrong. It never moves a label that is consistent
     with walking.
4. **Capture-point vote.** If at least half of a capture point's photos fall off the chain, all of them do.
5. **Repair.** A photo off the chain gets the time interpolation of its chain neighbours.
   * The change is kept only if it exceeds 30 m (twice the GPS noise).
   * Steps 3-5 run twice: the second round re-computes the visual support with the partners' repaired labels.

The descriptors come from the gallery runs, so the audit needs no forward pass and runs in seconds.

**Manual check of every repaired photo.** The audit repairs 38 of the 1,472 photos:
* all from collector "1", in 11 capture points;
* moved by a median of 71 m (at most 112 m).

For each, we compared the photo with the most similar photo labelled near its original position and the most
similar one near its repaired position (`data/label_audit_verification.csv`):

| verdict | photos |
|---|---|
| same scene as at the repaired position | 29 |
| same scene as at the original position (wrong repair) | 0 |
| cannot be checked (no photo near the repaired position, or both views equally plausible) | 9 |

The development version without the 30 m rule and the capture-point vote had 4 wrong repairs, all moves of
24-28 m. Those two rules removed them.

**Effect on the submitted model.**
* `submission_ensemble_repaired/` is `submission_ensemble/` with the repaired labels in its gallery. The
  descriptors are unchanged.
* Run end to end through the course loader on CPU:
  * 3 Dec frames, `video_train`: 15.28 → **11.23 m**; within 25 m 86 → 93 %; p90 31.9 → 21.6 m.
  * `video_test`: 11.59 → 11.58 m. No repaired photo lies near these spatially held-out cells.
* The package is 713 MB at 314 ms per image. It has not been uploaded.

**Ablations and sensitivity** (`scripts/eval_label_repair.py`). Retrieval only, gallery = our photos, k = 5, mean
error in metres. Zone A = Walnut St, 34th → Woodland Walk (129 frames). Zone B = 34th St at Chancellor Walk
(176 frames). The staff photos are queried against our photos only.

| labels | photos changed | video_train | > 25 m | zone A | zone B | video_test | staff photos |
|---|---|---|---|---|---|---|---|
| as recorded | 0 | 15.3 | 13.8 % | 41.8 | 21.5 | 11.5 | 19.0 |
| **repaired (default)** | 38 | **11.3** | **7.1 %** | **15.4** | **9.6** | 11.5 | 18.9 |
| without visual support (trajectory only) | 32 | 12.6 | 10.3 % | 15.8 | 19.7 | 11.5 | 19.8 |
| without capture-point vote | 31 | 12.0 | 8.9 % | 20.0 | 12.0 | 11.5 | 19.7 |
| without 30 m minimum move | 57 | 11.3 | 7.2 % | 14.5 | 9.5 | 11.4 | 19.0 |
| max walking speed 1.8 m/s | 24 | 14.6 | 14.1 % | 28.5 | 25.9 | 11.4 | 20.7 |
| max walking speed 2.5 m/s, slack 20 m | 20 | 14.4 | 13.7 % | 26.7 | 25.9 | 11.5 | 20.3 |
| visual threshold 0.30 / 0.40 | 38 / 38 | 11.3 | 7.1 % | 15.4 | 9.6 | 11.5 | 18.9 |

* **Each component is needed.** Without the visual support, zone B is not fixed: walking feasibility alone
  cannot tell whether capture point 27 or 28/29 jumped, and it picks the wrong one. Without the vote, the
  photos left behind in a jumped capture point keep wrong labels. The 30 m rule does not change these averages,
  but it removes the wrong repairs found by hand.
* **Sensitive to the maximum walking speed.** At 1.8 m/s most jumps fit inside the allowance and the gain is
  lost. Our collectors stood still at each capture point and walked about 10 m between points, so 1.5 m/s is a
  physical bound, not a fitted value. Still, the settings were compared on `video_train`: it is the only set of
  independent labels near the repaired photos, so it is a development set, not a clean test.

**What the phone's accuracy estimate says.**
* Flagged photos report a median 17 m (others 14 m), yet their labels are about 70 m off.
* As a detector it has some signal (AUC 0.78), but not enough to filter on. Dropping photos above 20 m catches
  10 of the 38 bad labels and also throws away 53 good photos. Above 15 m catches 23, at the cost of 98 good
  ones.

**How much of the "other collector" gap was label error?** In the paired test above, with repaired labels:
* same collector 10.4 → 9.5 m;
* other collector 29.8 → 25.4 m, with the share more than 25 m off falling from 24 % to 17 %.

Label errors explain part of the gap. Most of it is a real cross-session effect (another person, phone, time of
day).

**Limitations.**
* Recall is unknown. The audit only finds errors that break walking feasibility, so a session whose labels are
  all shifted by the same offset would pass unnoticed.
* Visual evidence exists only where sessions overlap: 399 photos have at least one confident cross-session
  match.
* The decisive independent test is the new collection at zones A and B (plan in `data/collection_targets.csv`).
  It gives new photos with fresh GPS at exactly the repaired places. **Done on 5 Dec (section 9): the repair
  wins there (47.5 → 31.0 m), and the new photos' GPS confirms all 33 repairs that they can check.**

**For future data collection.**
* Plot each session's labels against time; jumps and repeated identical coordinates are easy to see.
* Stand still for a few seconds before shooting, so the phone takes a fresh fix.
* Do not rely on the phone's reported accuracy.

**Files.**
* `scripts/audit_gps_labels.py`: the audit.
* `scripts/eval_label_repair.py`: the evaluation and ablation table.
* `data/label_audit.csv`: per photo, flag, repaired position, move and visual support.
* `data/label_audit_verification.csv`: the manual check.
* `data/all_repaired.csv`: `all.csv` with repaired labels; the originals are kept as `Latitude_gps` /
  `Longitude_gps`.
* `experiments/G4_megaloc_all_repaired`, `G5_boq_all_repaired`.
* `experiments/label_repair_ablation.csv`.
* `data/figures/label_repair.png`.

```bash
.venv/bin/python -I scripts/audit_gps_labels.py --write-galleries        # audit + repaired galleries (seconds)
.venv/bin/python -I scripts/eval_label_repair.py --device mps            # table + paired test above (first run ~5 min)
.venv/bin/python -I scripts/make_submission.py --retrieval G4_megaloc_all_repaired,G5_boq_all_repaired \
    --orient O4_orient_all_video --retrieval-k 5 --retrieval-tau 0.02 --out submission_ensemble_repaired
.venv/bin/python -I evaluate.py --name repaired --model submission_ensemble_repaired/model.py \
    --preprocess submission_ensemble_repaired/preprocess.py --weights submission_ensemble_repaired/model.pth \
    --csv data/video_train.csv data/video_test.csv --device cpu
```

## 9. New photos at zones A and B (Dec 5): independent test and gallery update

**Data.** 269 photos at 45 capture points, taken 5 Dec 12:49–13:17 with an iPhone 17 Pro, following the plan
in `data/collection_targets.csv`:
* 131 photos in zone A and 94 in zone B; the rest lie between the two.
* The collector stood still before each spot. The phone reported a median GPS accuracy of 7.1 m (older photos:
  14 m).
* Processed with `build_dataset.py` and `clean_and_split.py` into `data_dec5/`; nothing was dropped.
* Merged as `data/supp_dec5.csv`, with images in `data/images/supplement/`. `data/all_supp.csv` is `all.csv`
  plus these photos.
* The raw HEIC files are in the team Drive's `supplement/` folder.

**1. Independent test of the label repair.** The repair was frozen on 4 Dec, before these photos existed. The
new photos are another day, another phone, at exactly the repaired spots. Gallery = the older 1,482 photos.

| gallery labels | end to end: mean / median / ≤ 25 m | zone A | zone B |
|---|---|---|---|
| as recorded (`submission_ensemble/`) | 47.5 / 34.9 m / 43 % | 56.6 m | 35.9 m |
| **repaired** (`submission_ensemble_repaired/`) | **31.0 / 15.3 m / 66 %** | **37.0 m** | **20.2 m** |

The end-to-end numbers run through the course loader on CPU. The zone numbers are retrieval only (ensemble,
k = 5). With MegaLoc alone (k = 1) the repair takes the mean from 43.3 to 25.2 m.

**2. Direct check of every repaired label** (`data/label_repair_check_dec5.csv`).
* 33 of the 38 repaired photos have a new photo of the same scene: cosine ≥ 0.35, compass headings within
  45 deg, among the top 3.
* For all 33, that new photo's GPS is closer to the repaired label than to the recorded one: median 3 m versus
  75 m.
* This includes 8 of the 9 photos the manual check could not verify (section 8).
* Re-running the audit on `all_supp.csv` changes nothing: the same 38 photos with identical repairs, and none of
  the new photos flagged. The number of photos with cross-session visual evidence rises from 399 to 631
  (`data/label_audit_all_supp.csv`).

**3. What is still wrong without the new photos in the gallery: coverage.** With the repaired gallery:
* new photos on the sidewalk next to the buildings, where the older photos are: mean 6.2 m (141 photos);
* new photos on the opposite sidewalk (north side of Walnut St, west side of 34th St): 57.8 m (128 photos).

By distance to the nearest older photo:

| nearest older photo | new photos | mean | median | > 25 m |
|---|---|---|---|---|
| < 10 m | 144 | 6.1 m | 3.7 m | 3 % |
| 10–20 m | 89 | 51.4 m | 30.0 m | 58 % |
| 20–40 m | 36 | 78.3 m | 71.8 m | 94 % |

Retrieval works when the gallery holds a photo taken from the same spot. Across the street, the view shows
other facades and the match lands elsewhere.

**4. Adding the new photos to the gallery** (`scripts/eval_new_photos.py`). Retrieval only, ensemble, k = 5,
tau = 0.02, mean error in metres. None of the queries is from 5 Dec, except the last column.

| gallery | 3 Dec frames (1,830) | frames zone A | frames zone B | `video_test` | staff photos | new photos |
|---|---|---|---|---|---|---|
| older photos, labels as recorded | 14.4 | 41.8 | 21.1 | 11.5 | 19.0 | 47.4 |
| older photos, repaired labels | 11.3 | 15.4 | 9.2 | 11.5 | 18.9 | 30.7 |
| older + new photos, labels as recorded | 13.2 | 29.2 | 16.7 | 12.1 | 18.7 | 11.9* |
| **older + new photos, repaired labels** | **11.3** | **13.9** | **8.8** | 12.0 | 18.8 | 6.0* |

\* Leave one capture point out: the gallery still holds the same person's photos from the same day, so this is
optimistic.

* **New photos alone help a lot when the labels are wrong** (14.4 → 13.2), because correct neighbours outvote
  the wrong ones. With repaired labels the gain shrinks: the repair had already fixed most of zones A and B.
* **The `video_test` loss (11.5 → 12.0) is one clip.** IMG_4132 (33rd St) was filmed at 17:22, after dark. In 6
  of its frames, one new photo 160–190 m away enters the top 5 and pulls the weighted mean away. No other frame
  changes by more than 5 m.
* **End to end** (`submission_ensemble_dec5/`, course loader, CPU):
  * `video_train`: 11.04 m, versus 11.23 m (repaired only) and 15.28 m (as recorded);
  * `video_test`: 12.16 m, versus 11.58 and 11.59 m.

**5. Retrieval settings.** We searched k, tau and the MegaLoc weight in the ensemble on two cross-day sets:
the new photos against the older repaired gallery, and the 3 Dec frames against the enlarged gallery
(`experiments/new_photos_settings.csv`). No setting wins on both:
* MegaLoc alone is best on the new photos (25.6 versus 30.7 m for the ensemble). BoQ is much worse there.
* The 50/50 ensemble is best on the frames (11.2 versus 11.9 m).

We kept k = 5, tau = 0.02 rather than fit the settings to these sets.

**6. Orientation.** We made randomly rotated copies of the new photos, which the orientation network never saw.
All 269 were turned upright: the end-to-end error is 0.00 m, since the photos themselves are in the gallery.

**Package.** `submission_ensemble_dec5/` is the ensemble with a gallery of 1,751 photos: the older photos with
repaired labels, plus the new ones. It is 724 MB, the course loader fills 666/666 tensors, and CPU inference
takes 312 ms per image (120 images: about 40 s). **It is the recommended upload.** Its evidence:
* the repair, independently confirmed;
* correct coverage at the two weakest zones, from another day;
* the 3 Dec frames unchanged overall (11.3 m) and better at zones A/B;
* one night clip worse.

**Limitations.**
* The new photos are one person, one 28-minute session, two zones.
* Their benefit for the hidden test can only be argued from coverage, since no other-day photos of these spots
  exist outside the gallery.
* The LOPO number (6.0 m) is optimistic.

**For the next collection.** Both sidewalks of every street, as the coverage table shows. The far sidewalks of
zones C, D and E are still empty (`data/collection_targets.csv`, priorities 3–4).

```bash
# raw HEIC deleted locally (5 Dec); re-download supplement/ from the team Drive into data_download/Dataset_dec5/ first
.venv/bin/python -I scripts/build_dataset.py --raw data_download/Dataset_dec5 --starter "" --out data_dec5
.venv/bin/python -I scripts/clean_and_split.py --data data_dec5     # then: data_dec5/all.csv -> data/supp_dec5.csv
                                                                    # (group ids offset), images -> data/images/supplement
.venv/bin/python -I scripts/build_gallery.py --name G6_megaloc_all_supp --csv all_supp.csv --arch megaloc
.venv/bin/python -I scripts/build_gallery.py --name G7_boq_all_supp --csv all_supp.csv --arch boq
.venv/bin/python -I scripts/audit_gps_labels.py --csv all_supp.csv --galleries G6_megaloc_all_supp,G7_boq_all_supp \
    --write-galleries                                               # -> G6/G7_*_repaired, data/all_supp_repaired.csv
.venv/bin/python -I scripts/eval_retrieval.py --arch megaloc --queries supp_dec5.csv   # caches the new photos'
.venv/bin/python -I scripts/eval_retrieval.py --arch boq --queries supp_dec5.csv       # descriptors (and frames')
.venv/bin/python -I scripts/eval_new_photos.py                      # sections 1-5 above
.venv/bin/python -I scripts/make_submission.py --retrieval G6_megaloc_all_supp_repaired,G7_boq_all_supp_repaired \
    --orient O4_orient_all_video --retrieval-k 5 --retrieval-tau 0.02 --out submission_ensemble_dec5
```

## 10. New photos of 6 Dec: independent test, and whether to add them

**Data.** 703 photos (722 raw; 19 byte-identical duplicates removed) taken on 6 Dec, 13:18–14:32, with an iPhone 17
Pro, at 111 capture points over the middle and south of the region: zone C 133, zone E 158, zone B 8, elsewhere 404.
They cover 26 of the 51 priority-2 and 22 of the 31 priority-3 collection targets. The phone reported a median GPS
accuracy of 13.8 m (5 Dec: 7 m). 203 photos lie 10–40 m from the nearest older photo, i.e. in gaps of the gallery.
Files: `data/supp2_dec6.csv` (capture points 214–324), `data/images/supplement2/`, `data/all_supp2.csv`,
`data_dec6/` (build_dataset + clean_and_split output).

**Label audit with the new photos** (`audit_gps_labels.py --csv all_supp2.csv`). The 38 repairs of section 8 come
out identical (0.00 m change). One new photo is flagged: IMG_8758, labelled 37 m from the photo taken 10 s later,
which nobody can walk; the audit moves it to the time interpolation of its neighbours.

**1. Independent test of the leaderboard package** (`submission_ensemble_dec5`, end to end on CPU, the new photos
were never seen): **18.8 m** mean, median 8.5 m, 78 % within 25 m. Retrieval only, by place:

| new photos | mean error |
|---|---|
| zone C / zone E / elsewhere | 10.9 / 30.0 / 16.1 m |
| nearest gallery photo < 10 m away (500 photos) | 8.2 m |
| 10–20 m away (165) | 42.9 m |
| 20–40 m away (38) | 40.7 m |

Coverage decides again: next to a gallery photo the model is as good as on the frames of 3 Dec.

**2. Does adding them help on other days?** (`scripts/eval_supp2.py`, retrieval only, ensemble k = 5.) Queries that
share no day with the 6 Dec photos:

| queries | without 6 Dec | with 6 Dec |
|---|---|---|
| 3 Dec frames (1,830) | 11.25 | **10.88** |
| … zone C / zone E frames | 15.6 / 7.5 | **14.1 / 6.7** |
| … video_test | 12.03 | **11.87** |
| 5 Dec photos (269), against the older photos | **30.7** | 38.2 |
| … of which a confident match exists (best similarity ≥ 0.25, 145) | 6.0 | 6.0 |
| … of which none does (124) | **59.6** | 75.9 |
| course-staff photos (10) | **18.8** | 19.5 |

* The new photos help where they are (zones C and E of the 3 Dec frames) and change nothing for queries that have
  a confident match.
* All of the loss on the 5 Dec photos comes from queries without any matching gallery photo: the north sidewalk of
  Walnut St, never photographed. Their prediction is the position of an unrelated photo (best similarity ~0.17,
  headings ~90° apart); the 6 Dec photos are new, distant distractors for them (errors 100–190 m → up to 230 m).
* The staff photos move both ways (three better, two worse): within noise for 10 photos.
* Tried and rejected: hedging low-confidence queries (best similarity below 0.2–0.3) towards the gallery's
  geometric median or a smoothed top-20. Similarity does not separate right from wrong matches well enough
  (many correct 3 Dec matches score below 0.25); the median fallback makes every set worse, the smoothed one is
  mixed.
* Settings (`experiments/supp2_settings.csv`): MegaLoc alone (w = 1, k = 5, tau = 0.01) has the best mean over the
  three independent sets (19.3 vs 22.4 m), entirely because of the 5 Dec queries without a match; the ensemble is
  better on the 3 Dec frames (10.9 vs 11.7 m). Kept the deployed setting.

**3. Package** `submission_ensemble_dec6/` (ensemble, gallery G8/G9_all_supp2_repaired = 2,454 photos, 753 MB), end to
end on CPU: video_train **10.61 m** (median 8.2, 95 % within 25 m; dec5: 11.04), video_test **11.99 m** (12.16),
the 703 new photos randomly rotated 0.07 m (all turned upright; the one repaired photo keeps its audited label). Speed
equal to dec5 measured in the same session (~390 ms/img on our M4 that evening; 444 ms/img for dec5 on the backend).
Not uploaded.

**Reading.** dec6 is a little better on the largest independent set (3 Dec frames) and covers new places; it is worse
only for photos taken where no gallery photo exists, and the 9.7 m leaderboard score implies the hidden photos have
few of those. Expected effect on the leaderboard: small, probably positive, not guaranteed.

```bash
# raw HEIC: supplement2/ of the team Drive dataset folder -> data_download/Dataset_dec6/Dataset/supplement2/
.venv/bin/python -I scripts/build_dataset.py --raw data_download/Dataset_dec6/Dataset --starter "" --out data_dec6
.venv/bin/python -I scripts/clean_and_split.py --data data_dec6   # then: data_dec6/all.csv -> data/supp2_dec6.csv
                                                                  # (capture points + 214), images -> data/images/supplement2
.venv/bin/python -I scripts/eval_retrieval.py --arch megaloc --queries supp2_dec6.csv --k 5 --tau 0.02   # caches the
.venv/bin/python -I scripts/eval_retrieval.py --arch boq --queries supp2_dec6.csv --k 5 --tau 0.02       # descriptors
# G8/G9_all_supp2 = G6/G7_all_supp + those cached descriptors (identical to build_gallery.py --csv all_supp2.csv)
.venv/bin/python -I scripts/audit_gps_labels.py --csv all_supp2.csv --galleries G8_megaloc_all_supp2,G9_boq_all_supp2 --write-galleries
.venv/bin/python -I scripts/eval_supp2.py
.venv/bin/python -I scripts/make_submission.py --retrieval G8_megaloc_all_supp2_repaired,G9_boq_all_supp2_repaired \
    --orient O4_orient_all_video --retrieval-k 5 --retrieval-tau 0.02 --out submission_ensemble_dec6
```
