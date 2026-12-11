# Progress log: 40% prototype

This file records what has been done, what was decided and why, and what we found.
It is the shared record for the group (Hamad, Haseebullah, Fizza) and the hand-off
note for any Claude session (Claude Code or Claude desktop). New entries go at the
bottom of each step. **Every number here comes from an actual run or listing; nothing
is estimated.**

Target: 40% Progress Evaluation, **Wednesday 16 December 2026**. Prototype finished by
Sunday 13 December.

## Status at a glance

| Step | What | Status |
|---|---|---|
| 0 | Repo setup (layout, requirements, .gitignore, README) | Done |
| 1 | Data access: bucket verified, downloader, local sample | Done |
| 2 | Dataset class, normalisation, conventional + event-wise + LOEO splits | Not started (plan awaiting approval) |
| 3 | U-Net model + training loop + CPU smoke test | Not started |
| 4 | Evaluation: metrics, gap, figures, summary.md | Not started |
| 5 | Colab notebook (resume-safe) | Not started |
| 6 | Web demo (FastAPI, CPU) | Not started |

## Step 0: Repo setup (11 Dec 2026)

- Created the layout from CLAUDE.md: `src/`, `configs/`, `scripts/`, `notebooks/`,
  `app/`, `tests/`, `results/`, plus `docs/` for this log.
- `requirements.txt` lists the libraries from the brief.
- `.gitignore` keeps data, checkpoints and `.tif` files out of git, except small demo
  samples under `app/samples/`.
- Renamed `readme.md` to `README.md` and wrote run instructions (local and Colab).

## Step 1: Data access (11 Dec 2026)

### Bucket listing (read-only, over the public HTTPS JSON API)

Listed `gs://sen1floods11/v1.1/` without any account. Findings:

- Paths match CLAUDE.md:
  - `v1.1/data/flood_events/HandLabeled/S1Hand/`: **446** files, 729.5 MB in total
  - `v1.1/data/flood_events/HandLabeled/LabelHand/`: **446** files, 2.6 MB in total
  - `v1.1/splits/flood_handlabeled/`: `flood_train_data.csv`, `flood_valid_data.csv`,
    `flood_test_data.csv`, **and `flood_bolivia_data.csv`** (not mentioned in the brief)
- The HandLabeled folder also holds `S2Hand/`, `JRCWaterHand/` and `S1OtsuLabelHand/`;
  we do not need them.
- File naming: `<Event>_<id>_S1Hand.tif` and `<Event>_<id>_LabelHand.tif`,
  e.g. `Bolivia_103757_S1Hand.tif`. The event is the prefix before the first underscore,
  as CLAUDE.md says. One event name contains a hyphen: `Sri-Lanka`.
- Total download for our needs is about 732 MB, well under the 2 GB limit.

### Events and tile counts (from the filenames)

| Event | Tiles |
|---|---|
| Bolivia | 15 |
| Ghana | 53 |
| India | 68 |
| Mekong | 30 |
| Nigeria | 18 |
| **Pakistan** | **28** |
| Paraguay | 67 |
| Somalia | 26 |
| Spain | 30 |
| Sri-Lanka | 42 |
| USA | 69 |
| **Total (11 events)** | **446** |

**Pakistan IS one of the Sen1Floods11 events (28 tiles).** This affects Research
Question 5.3, which says Pakistani riverine monsoon flooding is absent from the training
data. The wording needs fixing; see "Open questions" below.

### Official split (CSV row counts)

| Split | Tiles | Events present |
|---|---|---|
| train | 252 | 10 (all except Bolivia) |
| valid | 89 | the same 10 |
| test | 90 | the same 10 |
| bolivia | 15 | Bolivia only |

So the official split **does mix every event across train, valid and test** (as expected),
and Bolivia is kept apart as a separate held-out test set. 252 + 89 + 90 + 15 = 446.
A full per-event breakdown will be written to `results/splits/` in Step 2.

### Downloader: `scripts/download_data.py`

- Uses only the Python standard library and public HTTPS, so it needs no Google
  account, no gsutil and no installed requirements.
- Fetches `S1Hand/`, `LabelHand/` and the four split CSVs into `--out`.
- Resumable: it skips files whose local size matches the bucket, writes to `.part` first
  and renames only once complete, and retries with back-off.
- `--sample N` picks N tiles round-robin across events (deterministic), so a small
  local sample still covers many events. `--dry-run` lists without downloading.
- Tested locally: `--sample 10` fetched 24 files (16.2 MB); re-running skipped all 24.
  `--sample 11` then fetched just 2 more files.

### What the tiles actually contain (checked on the 11 local samples)

- S1Hand: float32, shape (2, 512, 512), band 1 = VV, band 2 = VH, in dB.
- LabelHand: int16, values -1 / 0 / 1 (Paraguay sample has no -1 at all).
- **CRS is EPSG:4326 (lat/lon), pixel size 8.98e-5 degrees** (about 10 m). So the
  demo's area in km² must convert degrees to metres using the tile's latitude; it
  cannot just multiply by a fixed 10 m x 10 m.
- **Some SAR pixels are NaN.** Bolivia_103757: 160,521 NaN pixels, all labelled -1.
  Somalia_1068756: 913 NaN pixels, 780 of them labelled 0 or 1. Decision: any pixel with
  a NaN in VV or VH is treated as nodata (label set to -1), so the model is never scored
  on input it cannot see.
- Raw values go well beyond the clip ranges (e.g. VV up to +29.9 dB in Spain, down to
  -50.7 dB in India), so clipping before scaling matters.

Local environment: `.venv` with torch 2.15.0+cpu, segmentation-models-pytorch 0.6.0,
rasterio 1.5.2, fastapi 0.167.0.

**Local sample on this PC:** 11 tiles, one per event (17.6 MB), in
`data/sen1floods11/` (git-ignored). The full dataset is downloaded only on Colab.

### Proposal Table 4 (357/45/44 tiles, 8/1/2 events) cannot be reproduced

Computed from the real per-event counts above:
- **No single event has 45 tiles**, so a 1-event validation set of 45 is impossible.
- The only 2-event test set of exactly 44 tiles is Nigeria + Somalia.
- The closest real 8/1/2 splits (train / valid / test tiles):
  - 360 / 42 / 44: valid Sri-Lanka, test Nigeria + Somalia
  - 358 / 42 / 46: valid Sri-Lanka, test Nigeria + Pakistan
  - 359 / 42 / 45: valid Sri-Lanka, test Bolivia + Mekong (or Bolivia + Spain)

The final choice is Hamad's (see Open questions); Table 4 must be updated to the real numbers.

## Plan for Steps 2-6 (awaiting Hamad's approval)

**Step 2: data and splits** (`src/data.py`, `src/utils.py`, `scripts/make_splits.py`)
- `Sen1Floods11Dataset`: reads the S1 tile (2 x 512 x 512, dB) and its label with rasterio.
  Marks NaN SAR pixels as nodata (label -1) and fills them with the clip minimum, clips VV to [-23, 0] and VH to [-28, -5]
  (ranges from config), scales to [0, 1], returns float32 image and int64 label (-1 kept).
- Augmentation (train only, switchable): random horizontal / vertical flip and 90-degree
  rotation, applied identically to image and label.
- Split manifests written to `results/splits/` as CSVs (`tile_id, event, partition`):
  - `conventional.csv`: the official train/valid/test (+ Bolivia flagged as `bolivia`).
    Also prints a per-event x partition table that shows the leakage.
  - `eventwise.csv`: one fixed 8/1/2-event split; events listed in the config, not drawn
    at random.
  - `loeo_<Event>.csv`, one per event (11 folds): test = that event; validation = a fixed
    other event (rule: the next event in alphabetical order, wrapping around) so every
    fold is deterministic and documented; train = the remaining 9.
- Tests (`tests/test_data.py`): no event in two partitions of any event-wise or LOEO
  manifest; every tile appears exactly once per manifest; nodata stays -1 and is masked;
  shapes (2,512,512) / (512,512) and dtypes float32 / int64; values in [0, 1].

**Step 3: model and training** (`src/model.py`, `src/train.py`, `configs/*.yaml`)
- `smp.Unet("resnet34", encoder_weights="imagenet", in_channels=2, classes=1)`.
- Loss: masked BCE-with-logits + masked soft Dice (nodata pixels excluded from both).
- AdamW + cosine LR, AMP on CUDA only, early stopping on validation IoU, best checkpoint saved.
- Per-epoch CSV log (loss, val IoU/precision/recall/F1, LR, time). Seeds fixed for
  Python, NumPy and torch; `cudnn.deterministic` on.
- Configs: `base.yaml` (shared), `conventional.yaml`, `eventwise.yaml`, `loeo.yaml`
  (fold given on the command line), `smoke.yaml` (CPU, 2 batches, 1 epoch, no ImageNet
  download needed if offline).
- `python -m src.train --config configs/smoke.yaml` must pass on this PC.

**Step 4: evaluation** (`src/evaluate.py`, `src/metrics.py`)
- Water-class IoU, precision, recall, F1 from TP/FP/FN summed over the whole test set;
  mean per-tile IoU as a secondary number (tiles with no water and no prediction skipped
  for that mean, and the count reported).
- Gap = conventional IoU - mean LOEO held-out IoU; per-event LOEO table.
- Outputs: `results/metrics_*.csv`, `results/summary.md`, figures (training curves,
  LOEO bar chart with a conventional reference line, 6-8 VV | label | prediction panels).

**Step 5: Colab** (`notebooks/colab_run.ipynb`)
- Mount Drive, clone, pip install, download to Drive once, run conventional, LOEO loop,
  evaluation. Each run writes `DONE` + metrics on Drive; finished runs are skipped.
- The runtime per run will be measured on the first real Colab run, not guessed.

**Step 6: web demo** (`app/`)
- FastAPI `POST /predict` (GeoTIFF upload) -> JSON with base64 PNG overlay, water pixel
  count, pixel area from the GeoTIFF transform (Sen1Floods11 is EPSG:4326, so degrees are
  converted to metres at each row's latitude; metre-based CRSs are used directly),
  and area in km². `GET /` serves a one-page HTML/JS frontend. 2-3 sample tiles in
  `app/samples/`. Model loaded once at start-up from a checkpoint path in config.

## Open questions for Hamad / supervisor

1. **Pakistan in Sen1Floods11.** Pakistan has 28 hand-labelled tiles. RQ 5.3 must change
   from "absent from training data" to something like "under-represented, and only one
   event; 2022 and 2025 events are absent". With LOEO we can also report the Pakistan
   fold separately (train without Pakistan, test on Pakistan), which directly answers
   how the model does on unseen Pakistani flooding.
2. **Conventional test set.** Should the within-dataset number use only the official
   `test` (90 tiles), or `test` + `bolivia`? Proposed default: official `test` only, with
   Bolivia reported separately, since that is how the Sen1Floods11 paper reports it.

3. **Fixed event-wise split (Step 2 b-i).** Pick one of the real 8/1/2 options above.
   Recommended: 360 / 42 / 44 (valid Sri-Lanka, test Nigeria + Somalia), the closest to
   Table 4, which keeps Pakistan in training so it is covered by its own LOEO fold instead.

## How to continue (for a new Claude session or a group member)

1. Read `CLAUDE.md` (rules), then this file (state).
2. Check `git log --oneline` for the last finished step.
3. Continue with the first step that is not "Done" in the status table.
