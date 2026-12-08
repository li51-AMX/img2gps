# Img2GPS — handoff notes (5 Dec 2026)

Start here. This note has the current state and what is left. The full record of every experiment, with
numbers, is `README.md`: section 7 covers the current model, section 8 the exploratory component, section 9 the
5 Dec photos.

## 0. Status and what is left before the 8 Dec deadline

**Deliverables:** leaderboard model, 5-page report, video of at most 10 minutes (every member presents and it
must show the exploratory component), code, and the Hugging Face dataset link.

| item | status |
|---|---|
| Leaderboard | Best own-data score is **9.7 m**, from `submission_ensemble_dec5/`, uploaded 5 Dec 23:35 UTC (before: 17.6 m, `submission/`). |
| Next upload | Candidate: `submission_ensemble_dec6/` (adds the 703 photos of 6 Dec; README section 10). Offline a little better on the 3 Dec frames (10.6 vs 11.0 m) and covers new places; worse only where no gallery photo exists. The team decides; tell everyone before uploading. |
| F3 entry (8.3 m, trained on earlier cohorts' data, forbidden) | Withdrawn in the README. Still listed on the leaderboard (staff were not asked to remove it); the report's page-1 notice says it is invalid and that our valid score is 9.73 m. |
| Exploratory component | Done (README sections 8–9): auditing and repairing our GPS labels, now confirmed by the independent test on the 5 Dec photos. |
| New photos | 5 Dec: 269 photos at zones A/B, in `submission_ensemble_dec5/` (README section 9). 6 Dec: 703 photos over the middle and south (zones C, E and between), in `submission_ensemble_dec6/` (README section 10). Still empty: the north sidewalk of Walnut St and the far sidewalk of zone D. |
| Report and video | Not started. Section 7 maps report parts to README sections and figures. |
| Hugging Face dataset | Re-exported 6 Dec (README section 5): photos stored as the iPhone writes them, audited labels, 5 Dec photos included, video frames as a second config. The course baseline trained on it: 34 m on our test split vs 112 m with the course toy data. **Upload it with a team account** and put the link in the report. |

## 1. What is in the Drive folder

| path | content |
|---|---|
| `HANDOFF.md`, `README.md` | this note; the full experiment record |
| `figures/` | every figure for the report (PNG, viewable in the browser) |
| `upload_ready/<package>/` | ready-to-upload packages: `model.py`, `preprocess.py`, `model.pth` (section 2); `submission_ensemble_dec5/` is the one on the leaderboard (9.7 m) |
| `img2gps_project_2026-12-04_v2.zip` | everything needed to run, evaluate and rebuild (section 10); unzip, then copy the `upload_ready/` folders next to `scripts/` if you want to evaluate them |
| `img2gps_update_2026-12-05.zip` | the 5 Dec changes only (section 10): new photos, galleries G6/G7, new scripts, updated docs. Unzip it **over** the v2 folder (same `REAL_project/` layout) and let it replace files |
| `old/` | the morning version of the bundle (superseded) |

## 2. The model and the packages

1. An orientation network (MobileNetV3-Small, run `O4_orient_all_video`) turns rotated photos upright.
2. **Retrieval:** frozen place-recognition networks compute one descriptor per image. The prediction is the
   position of the most similar of our 1,482 labelled photos (the "gallery", stored in `model.pth`).
   * MegaLoc is DINOv2 ViT-B/14 + aggregation; BoQ is Bag-of-Queries. Both have MIT-licensed weights.
   * The ensemble averages the two cosine similarities and takes a softmax-weighted mean over the 5 nearest
     photos (k = 5, tau = 0.02).

There is no regression network any more: blending one in made results worse on other days.

| package | what | size | CPU time | video_test* | starter* | use |
|---|---|---|---|---|---|---|
| `submission_ensemble_dec6/` | the same + 6 Dec photos (2,454) | 753 MB | ≈ dec5 | § | § | candidate, not uploaded |
| **`submission_ensemble_dec5/`** | ensemble, repaired labels + 5 Dec photos (1,751) | 724 MB | 312 ms/img | ‡ | ‡ | **on the leaderboard: 9.7 m** |
| `submission_ensemble/` | MegaLoc + BoQ | 713 MB | 336 ms/img | **15.1** | **20.1** | superseded |
| `submission/` | MegaLoc | 487 MB | 169 ms/img | 16.1 | 21.2 | leaderboard 17.6 m (4 Dec); fallback if 724 MB is too big |
| `submission_boq/` | BoQ | 232 MB | 184 ms/img | 16.4 | 23.4 | fallback if 713 MB is too big to upload |
| `submission_ensemble_repaired/` | ensemble, 38 labels repaired | 713 MB | 314 ms/img | unchanged† | unchanged† | fallback if the 5 Dec photos cause trouble |

\* Mean error in metres, with a gallery of train-split photos only. video_test = 3 Dec frames at spots held out
from the gallery; starter = the 10 course photos (another season). The leaderboard has 120 images, so even the
ensemble takes about 40 s on our CPU (the limit is 7 minutes).
† No repaired photo lies near these photos (final packages: video_test 11.59 → 11.58 m). The gain is on the
3 Dec frames near the repairs: 15.3 → 11.2 m (section 6).
‡ End to end with the final gallery: video_train 11.04 m (as recorded: 15.28), video_test 12.16 m (11.59; one night
clip got worse), staff photos 18.8 m (19.0). On the 5 Dec photos, the repair alone takes the older gallery from 47.5
to 31.0 m (README section 9).
§ End to end: video_train 10.61 m, video_test 11.99 m; the 6 Dec photos themselves scored 18.8 m with dec5 (independent test). On the 5 Dec photos the larger gallery is worse (30.7 → 38.2 m), all of it from photos with no matching gallery photo (README section 10).

**To upload:** the three files of one package (not `__pycache__`). Use one Group ID for the whole team and post
in the team chat before every upload.

## 3. Setup

```bash
cd REAL_project
python3 -m venv .venv
.venv/bin/pip install "torch==2.9.1" torchvision pandas scikit-learn pillow pillow-heif matplotlib tabulate certifi
# if torchvision weight downloads fail with an SSL error:
export SSL_CERT_FILE=$(.venv/bin/python -c "import certifi; print(certifi.where())")
```

Scripts pick the device themselves (`--device auto`: CUDA, then Apple MPS, then CPU). Always run Python
with `-I`, as in every command below.

## 4. How to evaluate an idea (keep this protocol so numbers stay comparable)

* The gallery is the **train split only** (`data/train.csv`). Choose any hyperparameter on **val**
  only. Report test, `video_test` and the starter photos (`external.csv`).
* `video_test` and starter matter most: the hidden test set is photos taken by other people on
  another day.
* **New descriptor or retrieval variant:** run `python -I scripts/eval_retrieval.py --arch megaloc` (or
  `--arch boq`). Descriptors are cached in `experiments/feats/`; the MegaLoc and BoQ caches are included. To
  try a new network, add it to `build_backbone()` in `submission/model.py` and pass `--arch <name>`.
* **End-to-end** (orientation net + retrieval, through the course evaluator's own loading code): package
  a train-gallery version and run `evaluate.py`. This is the number to quote:

```bash
.venv/bin/python -I scripts/make_submission.py --retrieval G4_megaloc_train,G5_boq_train --orient O3_orient_video \
    --retrieval-k 5 --retrieval-tau 0.02 --out /tmp/eval_pkg
.venv/bin/python -I evaluate.py --name my_check --model /tmp/eval_pkg/model.py \
    --preprocess /tmp/eval_pkg/preprocess.py --weights /tmp/eval_pkg/model.pth \
    --csv data/val.csv data/test.csv data/video_test.csv data/external.csv --device cpu
```

* Rotated check sets: `python -I scripts/make_rotated_eval.py --csv val test external --out data/rot_eval`.

**Rebuild the packages** (no training needed; `make_submission.py` checks that the course loader fills every
tensor):

```bash
.venv/bin/python -I scripts/build_gallery.py --name G4_megaloc_all --csv all.csv --arch megaloc
.venv/bin/python -I scripts/build_gallery.py --name G5_boq_all --csv all.csv --arch boq
.venv/bin/python -I scripts/make_submission.py --retrieval G4_megaloc_all,G5_boq_all --orient O4_orient_all_video \
    --retrieval-k 5 --retrieval-tau 0.02 --out submission_ensemble
.venv/bin/python -I scripts/make_submission.py --retrieval G4_megaloc_all --orient O4_orient_all_video \
    --retrieval-k 1 --retrieval-tau 0.005 --out submission
.venv/bin/python -I scripts/make_submission.py --retrieval G5_boq_all --orient O4_orient_all_video \
    --retrieval-k 5 --retrieval-tau 0.01 --out submission_boq
# repaired labels (section 6): writes experiments/G4_megaloc_all_repaired, G5_boq_all_repaired
.venv/bin/python -I scripts/audit_gps_labels.py --write-galleries
.venv/bin/python -I scripts/make_submission.py --retrieval G4_megaloc_all_repaired,G5_boq_all_repaired \
    --orient O4_orient_all_video --retrieval-k 5 --retrieval-tau 0.02 --out submission_ensemble_repaired
```

## 5. New photos (5–6 Dec): where, how, and what to do with them

More gallery photos are the strongest lever measured so far: going from 1,031 to 1,482 photos took video_test
from 16.1 to 13.0 m. New days and new people help most; more of the same session does not.

**Where:** `figures/collection_priority_map.png` is the field guide (in Chinese): numbered spots, walking order,
how to shoot. `figures/collection_plan.png` shows the evidence behind the zones. Waypoints are in
`data/collection_targets.csv` and `.kml` (import the KML into Google My Maps to follow it on a phone).
* Zone A: Walnut St, 34th → Woodland Walk.
* Zone B: 34th St at Chancellor Walk.
* Then C (34th St, Smith → Spruce) and E (the 33rd St bend).

**How:**
* Take photos, not video, on a day and at a time of day we do not have yet.
* Every 10–15 m, take 8 directions per spot, on both sidewalks.
* **Before each spot, stand still for a few seconds so the phone gets a fresh GPS fix.** This is the lesson
  from section 6: our worst labels came from GPS jumps and a stale fix. Check the location in the photo's ⓘ
  panel now and then.

**Done for the 5 Dec photos (README section 9).** Repeat these steps for any further collection:
1. **Independent test first.** Before adding them to any gallery, run the new photos as queries through
   `evaluate.py` on the current package. On 5 Dec this confirmed the label repair: 47.5 → 31.0 m.
2. **Process them into a separate folder.**
   * `build_dataset.py --raw <folder> --starter "" --out data_<day>`, then `clean_and_split.py --data data_<day>`.
   * Copy the images to `data/images/<folder>/` and the rows, with group ids offset, to `data/<name>.csv`.
   * Raw HEIC photos are on the team Drive (`data_download/DATASET_SOURCE.txt`).
3. **Rebuild the galleries, re-run the audit, repackage** (commands at the end of README section 9).
4. Upload the Hugging Face dataset (re-exported 6 Dec, `data/hf_dataset/`).

**Still uncovered:** the far sidewalks of zones C, D and E. The 5 Dec test shows why they matter: new photos on a
sidewalk with no older photo nearby were 58 m off, versus 6 m on the covered side.

## 6. Exploratory component (README sections 8–9): wrong GPS labels

* Collector "1" has 38 photos labelled 30–112 m off: GPS jumps, and a stale fix reused for about 2.5 minutes.
  The iPhone reported 12–46 m accuracy for them, so filtering on the phone's own accuracy does not work.
* `scripts/audit_gps_labels.py` finds them from walking feasibility plus cross-session visual matches, and
  repairs them. It needs no hand labels and runs in seconds. Checked by eye: 29 repairs confirmed, 0 wrong,
  9 unverifiable (`data/label_audit_verification.csv`).
* Results (`scripts/eval_label_repair.py`, ablation table in README section 8):

  | | labels as recorded | repaired |
  |---|---|---|
  | 3 Dec frames (`video_train`), end to end | 15.28 m | 11.23 m |
  | zone A / zone B | 41.8 / 21.5 m | 15.4 / 9.6 m |
  | `video_test`, staff photos | unchanged | unchanged |
  | **5 Dec photos (independent), end to end** | **47.5 m** | **31.0 m** |

* **Independent confirmation (5 Dec photos, README section 9).** 33 of the 38 repaired photos have a same-scene
  photo from 5 Dec. Its fresh GPS fix is closer to the repaired label in all 33 cases: median 3 m, versus 75 m to
  the recorded label.

* Each part is needed. Walking feasibility alone cannot tell which side of a conflict jumped, so zone B stays
  at 19.7 m.
* Caveats for the report:
  * It is sensitive to the maximum walking speed: at 1.8 instead of 1.5 m/s most of the gain is lost.
  * `video_train` was used to compare settings, so it is a development set. The 5 Dec photos are the clean test.
  * Label errors explain only part of the "other collector" gap: 29.8 → 25.4 m, versus about 10 m against the
    same collector's photos.

## 7. Report and video material

| report part | README section | figures (`figures/`) |
|---|---|---|
| Data collection and cleaning | 1, 5 | `map_splits.png`, `gps_error_hist.png`, `heading_hist.png`, `coverage_map.png`, `coverage_by_collector.png` |
| Model design (iterative) | 2, 4, 7 | `ablation.png`, `curves.png` (regression era), `megaloc_failures.png` |
| Evaluation | 3, 4, 7 | `error_cdf.png`, `error_map.png`, leaderboard history table in section 4 |
| Exploratory component | 8 | `label_repair.png` (main figure), `label_error_examples.png` |
| Limitations and data advice | 7, 8 | `collection_plan.png` |

The video must show the exploratory component. `label_repair.png` panel (b) shows the stale-fix band and
panel (c) the same-scene pairs; those two make the point fastest.

## 8. Rules

* **One Group ID for the whole team, and tell the team before every leaderboard submission.** The
  leaderboard only shows our best score, but staff see every submission.
* **Only our own data.** Earlier cohorts' datasets are forbidden: the course hashes submitted datasets.
  `submission_f3_*` (old, used such data) is deliberately not in this bundle.
* Do not read anything from the test images except their pixels. That includes EXIF GPS or time and the
  CSV row order. Do not probe the leaderboard. The spec forbids gaming it, and TAs read the code.
* Pretrained networks are fine (cite them; see `THIRD_PARTY_LICENSES.txt` and README section 7).

## 9. What else is worth trying, and what was rejected

Worth trying:
1. **More gallery photos** (section 5).
2. **Fine-tune the place-recognition network on our region** with cross-day pairs: the Nov photos and the 3 Dec
   frames show the same spots on different days. Freeze most blocks and validate on held-out spots. A
   lightweight version on cached descriptors overfit (see below).

Already tried and rejected (README section 7):
* Bigger regression backbones, and fine-tuning DINOv2 as a regressor.
* Video frames in the retrieval gallery: worse on other days.
* Blending the regression with retrieval.
* Low-rank compression of MegaLoc's projection.
* Capture-point median labels.
* Snapping predictions to OSM walkways.
* Multi-scale test-time augmentation.
* Spatial-consensus kNN: better on the same day only.
* Training-free re-ranking of the top 10, by SIFT + RANSAC or by MegaLoc's local features.
* Alpha query expansion, and gallery-descriptor averaging over the same spot and heading.
* Fixed-region re-scoring: confusability penalty, place-level evidence, diffusion, geometric-median
  prediction, batch-mean centring, per-photo reliability bias, geocell prior, side crops.
* A learned transform (supervised whitening or a low-rank adapter) on frozen MegaLoc descriptors. It overfits,
  and other-day accuracy drops by 2–7 m.

The remaining failures are mostly *along-street* confusions on the boundary streets
(`figures/megaloc_failures.png`), plus the label errors of section 6.

## 10. What is in the zip

| path | content |
|---|---|
| `scripts/`, `train.py`, `evaluate.py`, `common.py`, `Proj A Template 2/` | code and the course evaluator |
| `README.md`, `HANDOFF.md`, `THIRD_PARTY_LICENSES.txt` | documentation |
| `data/images/`, `data/*.csv`, `data/figures/` | our photos (1,472), the course starter photos (10), 2,117 video frames, all splits, label audit, collection targets |
| `data_download/pretrained/` | MegaLoc, BoQ, DINOv2 weights (needed to build galleries and packages) |
| `experiments/O1_orient`, `O3_orient_video`, `O4_orient_all_video` | orientation nets |
| `experiments/G4_*`, `G5_*` | retrieval galleries: train split, all photos, all photos with repaired labels |
| `experiments/feats/megaloc`, `feats/boq` | cached descriptors for `eval_retrieval.py` and `eval_label_repair.py` |
| `experiments/*` (configs, metrics, logs only) | the record of every other run, without weights |

**`img2gps_update_2026-12-05.zip`** (unzip over the v2 folder): `README.md`, `HANDOFF.md`,
`scripts/audit_gps_labels.py` (changed), `scripts/eval_new_photos.py` (new), the 269 new photos
(`data/images/supplement/`, `data/supp_dec5.csv`, `data/all_supp*.csv`), the re-run label audits and the repair check,
`data_dec5/` (build output without its duplicate images), galleries `experiments/G6_*`, `G7_*`, cached descriptors
`experiments/feats/*/supp_dec5.pt`, and the evaluation records of section 9 of the README. It leaves out
`data/rot_eval/` (rotated copies for the orientation check; regenerate with `scripts/make_rotated_eval.py`).

Not included:
* Submission packages: they are in `upload_ready/` on the Drive, or rebuild them (section 4).
* `data/hf_dataset/`: regenerate it with `scripts/export_hf_dataset.py`.
* Raw HEIC photos and .MOV videos: on the team Drive (`data_download/*_SOURCE.txt`).
* The Python environment.
