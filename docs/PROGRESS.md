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
| 2 | Dataset class, normalisation, conventional + event-wise + LOEO splits | Done |
| 3 | U-Net model + training loop + CPU smoke test | Done |
| 4 | Evaluation: metrics, gap, figures, summary.md | Done (all 12 runs) |
| 5 | Colab notebook (resume-safe) | Done; conventional baseline ready to run |
| 6 | Web demo (FastAPI, CPU) | Done; runs with the baseline checkpoint |
| E | LOEO loop, Pakistan fold first, resume-safe | Done: 11 / 11 folds |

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

## Plan for Steps 2-6 (approved 14 Dec 2026)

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

## Decisions taken on 14 Dec 2026 (Hamad)

1. Event-wise split: **360 / 42 / 44** tiles, 8 / 1 / 2 events (valid Sri-Lanka, test Nigeria +
   Somalia). Pakistan stays in training there and gets its own LOEO fold.
2. Conventional baseline: scored on the official `test` split (90 tiles); Bolivia (15 tiles)
   reported separately, as in the Sen1Floods11 paper.
3. NaN radar pixels are nodata; demo area uses each tile's latitude.
4. Order changed for a live supervisor demo today (Mon 14 Dec): Steps 2+3, then Colab (5),
   web demo (6), evaluation (4), then the LOEO loop with the Pakistan fold first.

## Step 2: Dataset and splits (14 Dec 2026)

- `src/data.py`: reads a tile, marks NaN radar pixels as nodata, clips VV to [-23, 0] dB and
  VH to [-28, -5] dB, scales to [0, 1]. Training-only augmentation: random flips + 90-degree
  rotations (`train.augment: basic | none`).
- `scripts/make_splits.py` writes 13 manifests to `results/splits/` (one row per tile:
  `tile_id, event, partition`) plus a count table per manifest (`summary_*.csv`).
- **Conventional split leakage, confirmed:** 10 of the 11 events have tiles in train, valid
  AND test. Only Bolivia is kept apart (its own `bolivia` partition).
- **Event-wise split, real numbers:** train 360 tiles / 8 events, valid 42 / 1 (Sri-Lanka),
  test 44 / 2 (Nigeria, Somalia).
- **LOEO folds** (validation = next event alphabetically, wrapping round):

| Test event | Valid event | Train | Valid | Test |
|---|---|---|---|---|
| Pakistan | Paraguay | 351 | 67 | 28 |
| Bolivia | Ghana | 378 | 53 | 15 |
| Ghana | India | 325 | 68 | 53 |
| India | Mekong | 348 | 30 | 68 |
| Mekong | Nigeria | 398 | 18 | 30 |
| Nigeria | Pakistan | 400 | 28 | 18 |
| Paraguay | Somalia | 353 | 26 | 67 |
| Somalia | Spain | 390 | 30 | 26 |
| Spain | Sri-Lanka | 374 | 42 | 30 |
| Sri-Lanka | USA | 335 | 69 | 42 |
| USA | Bolivia | 362 | 15 | 69 |

- Tests (`tests/test_data.py`): no event in two partitions of any event-wise/LOEO manifest,
  every tile exactly once, NaN radar -> nodata, existing nodata kept, normalisation
  end-points, augmentation keeps image and label aligned, shapes/dtypes on a real tile.

## Step 3: Model and training (14 Dec 2026)

- `src/model.py`: `smp.Unet("resnet34", encoder_weights="imagenet", in_channels=2, classes=1)`,
  24,433,233 parameters. Loss = BCE + soft Dice, both computed only on labelled pixels.
- `src/train.py`: AdamW (lr 3e-4, weight decay 1e-4), cosine LR over 60 epochs, mixed precision
  on GPU only, early stopping after 10 epochs without validation-IoU improvement, best
  checkpoint kept. After training, the best checkpoint is scored on the test partition(s).
- Resume-safe: a run folder with `DONE` is skipped; an unfinished run resumes from `last.pt`
  (tested by simulating a disconnect after epoch 1: the rerun continued at epoch 2).
- `src/metrics.py`: TP/FP/FN over valid pixels -> IoU, precision, recall, F1.
- **CPU smoke test passes** on this PC: `python -m src.train --config configs/smoke.yaml`
  (LOEO Pakistan fold on the 11 local tiles, 1 epoch, 2 batches, about 12 s). Its metrics are
  meaningless (2 batches of training) and are not reported anywhere.
- 41 unit tests pass (`python -m pytest -q tests`).

## Step 5: Colab notebook (14 Dec 2026)

- `notebooks/colab_run.ipynb`: settings, GPU check, mount Drive, clone/pull repo, install
  `segmentation-models-pytorch` + `rasterio` (everything else is preinstalled on Colab),
  download data to Drive once and copy it to the local disk, then conventional baseline ->
  evaluation -> all LOEO folds -> evaluation, plus a progress cell.
- Data, run folders, checkpoints and results all live on Drive under `MyDrive/fyp/`.
- Runtime per run on a T4: **not measured yet**. The `seconds` column of each run's
  `log.csv` will give it; it will be recorded here once the first run reports it.

## Step 4: Evaluation (14 Dec 2026)

- `python -m src.evaluate --runs-dir RUNS --out-dir results --data-root DATA` reads every finished
  run (`DONE`), skips smoke runs, and writes:
  - `metrics_conventional.csv`, `metrics_eventwise.csv`, `metrics_loeo.csv`
  - `generalisation_gap.csv`: conventional `test` IoU - mean LOEO held-out IoU. Until all 11
    folds are done it is labelled **PARTIAL** in both the CSV and summary.md.
  - `summary.md`: all tables; every number is read from the run CSVs.
  - `figures/`: training curves per run (loss and validation IoU in two panels), the LOEO bar
    chart with the conventional IoU as a reference line, and example grids (VV | ground truth |
    prediction) for the conventional run and the Pakistan fold. Example tiles are chosen by a
    fixed rule: the wettest labelled tile of each event, then the next wettest.
- Tested on fake run folders in a temp directory (nothing written to `results/`); figures
  were rendered and checked visually for overlapping labels.

## Step E: LOEO loop (14 Dec 2026)

- `python -m src.train --config configs/loeo.yaml --fold all ...` runs the folds in
  `splits.loeo_order` from `configs/base.yaml`: **Pakistan first**, then Bolivia, Ghana, India,
  Mekong, Nigeria, Paraguay, Somalia, Spain, Sri-Lanka, USA.
- Resume-safe like every run: finished folds are skipped and an interrupted fold resumes
  from its last epoch. Notebook cell 9.

## Step 6: Web demo (14 Dec 2026)

- `app/inference.py`: reads the uploaded GeoTIFF (bands 1-2 = VV, VH), applies the same
  NaN handling and normalisation as training, predicts in 512 x 512 windows on CPU, computes
  the area per row from the GeoTIFF transform (latitude-aware for EPSG:4326), renders PNGs.
- `app/main.py`: FastAPI. `GET /` page, `GET /api/status`, `GET /api/samples`,
  `POST /api/predict` (upload), `POST /api/samples/{tile_id}` (bundled sample + hand label).
- `app/static/index.html`: one page, no external resources (works offline): upload or sample
  buttons; input | prediction | hand label side by side; area in km² and supporting numbers.
- Bundled samples (official **test** split, so not seen in conventional training), chosen
  for clear flooding and little nodata: Pakistan_849790 (66.8 % water in the label),
  India_747992 (44.8 %), USA_905409 (17.0 %).
- Tested with a throw-away smoke checkpoint (its predictions are meaningless): every
  endpoint works, a 512 x 512 tile takes about 0.6 s on this PC's CPU, bad files get a clear
  400 error. Tests in `tests/test_app.py` check the area maths (1 x 1 degree cell at the
  equator = 12,363 km²; half that at 60 degrees N; constant in UTM) and the API.
- How to run: [DEMO.md](../DEMO.md).

## Conventional baseline: first real results (Colab T4, 14 Dec 2026)

Source: Colab output of notebook cell 7 and `results/summary.md` (cell 8), pasted by Hamad.

- Training: early stopping ended the run after **17 epochs**; best validation IoU **0.6434** at
  **epoch 7** (`best.pt`). Validation IoU was noisy (0.40-0.64 between epochs).
- **T4 time: 10-12 s per epoch** (one epoch 17 s), 17 epochs in total, plus a one-off download
  of the ImageNet encoder weights. Measured, not estimated.

| Test set | IoU | Precision | Recall | F1 | Mean tile IoU | Tiles (IoU undefined) |
|---|---|---|---|---|---|---|
| Official `test` (within-dataset) | **0.6562** | 0.8453 | 0.7457 | 0.7924 | 0.3672 | 90 (5) |
| `bolivia` (event never seen in training) | 0.6728 | 0.8568 | 0.7580 | 0.8044 | 0.4239 | 15 (0) |

Observations (to discuss, not conclusions):
- Precision > recall: the model misses more water than it falsely adds. CLAUDE.md weights
  recall higher, so this matters for the mitigation phase.
- Mean tile IoU (0.37) is far below aggregate IoU (0.66): large, clearly flooded tiles are
  segmented well, many tiles with little or ambiguous water are not.
- Bolivia scores slightly higher than the within-dataset test set. It is one event of 15 tiles,
  so this says little on its own; the LOEO folds measure the gap properly.

### Demo samples with the baseline checkpoint (this PC, CPU)

Checked through both the demo and the evaluation code paths (identical results), so this is the
model, not a demo bug:

| Sample | Predicted area | Hand-labelled area | Tile IoU | Median VV, water vs dry |
|---|---|---|---|---|
| USA_905409 | 3.339 km² | 3.463 km² | 0.924 | -20.3 vs -11.0 dB |
| Pakistan_849790 | 1.863 km² | 14.460 km² | 0.118 | -10.0 vs -8.2 dB |
| India_747992 | 0.842 km² | 10.516 km² | 0.078 | -13.0 vs -9.0 dB |

On the Pakistan and India tiles the labelled water is barely darker than dry land in the radar
(open water is normally far darker, as in the USA tile). This is likely shallow water among
vegetation or crops, which radar shows poorly, labelled with help from optical imagery. The model
cannot see it, and this is exactly the kind of case the cross-region question is about.
About 0.5-0.7 s per tile on CPU.

## LOEO results and the generalisation gap (Colab T4, 14 Dec 2026)

Source: `results/summary.md`, `results/metrics_loeo.csv` and `results/generalisation_gap.csv`, all
written by `python -m src.evaluate` on Colab (notebook cell 10) and copied into the repo.

| Held-out event | IoU | Precision | Recall | F1 | Mean tile IoU | Tiles | Best epoch |
|---|---|---|---|---|---|---|---|
| Mekong | 0.8129 | 0.8407 | 0.9609 | 0.8968 | 0.5978 | 30 | 4 |
| Nigeria | 0.7530 | 0.9527 | 0.7822 | 0.8591 | 0.3950 | 18 | 13 |
| Spain | 0.7357 | 0.8302 | 0.8660 | 0.8477 | 0.4708 | 30 | 14 |
| Bolivia | 0.7100 | 0.7594 | 0.9160 | 0.8304 | 0.4792 | 15 | 12 |
| Sri-Lanka | 0.6511 | 0.7551 | 0.8254 | 0.7887 | 0.3997 | 42 | 5 |
| Ghana | 0.6337 | 0.7835 | 0.7682 | 0.7758 | 0.3616 | 53 | 12 |
| Paraguay | 0.5653 | 0.6538 | 0.8068 | 0.7223 | 0.4041 | 67 | 20 |
| USA | 0.5379 | 0.6527 | 0.7536 | 0.6995 | 0.3451 | 69 | 7 |
| India | 0.5137 | 0.8532 | 0.5635 | 0.6788 | 0.2443 | 68 | 14 |
| **Pakistan** | **0.3664** | 0.6297 | 0.4670 | 0.5363 | 0.2478 | 28 | 19 |
| Somalia | 0.2586 | 0.3887 | 0.4359 | 0.4109 | 0.1312 | 26 | 10 |

**Headline (as defined in CLAUDE.md):**
- Conventional (within-dataset) test IoU: **0.6562**
- Mean LOEO held-out IoU over the 11 events: **0.5944** (std 0.1692, median 0.6337)
- **Generalisation gap = 0.0618 IoU**

Additional numbers computed from the same CSVs (TP/FP/FN of `metrics_loeo.csv`):
- Pooled LOEO IoU over all 446 held-out tiles (each pixel weighted equally, not each event):
  **0.6210** (precision 0.7640, recall 0.7684), i.e. 0.0352 below the conventional number.
- 7 of 11 held-out events score below the conventional IoU; range 0.2586 (Somalia) to 0.8129 (Mekong).

**How to read this (for the presentation and Ch. 4 discussion):**
1. The *average* gap is small (about 0.06), but the *spread* across events is large (0.26 to
   0.81). The headline is not "the model fails on new events", it is "performance on a new event
   is unpredictable": good on some, poor on others. Pakistan (0.37) and Somalia (0.26) are
   the weakest.
2. **Pakistan is the second-worst held-out event.** That directly supports the project's
   motivation (a model trained elsewhere does poorly on Pakistani flooding).
3. **Confound: training-set size differs between protocols.** Every LOEO model trained on more
   tiles (325-400, mean 364.9) than the conventional model (252), because LOEO uses all other
   events while the official split keeps 89 + 90 + 15 tiles out of training. More training data
   favours LOEO, so the measured gap is probably an *underestimate*. Must be stated as a
   limitation. Bolivia shows the effect: unseen in both protocols, it scores 0.6728 with the
   conventional model and 0.7100 with its LOEO model.
4. The two numbers are computed on different test sets (90 mixed-event tiles vs each event in
   turn), so the gap compares protocols, not the same tiles.
5. India was not resumed: its log runs 24 epochs without a break (the Colab output display froze,
   training did not stop). Every fold ran uninterrupted.

**Possible follow-ups (not done; ask Hamad first):**
- Like-for-like per-event comparison: conventional IoU per event from
  `runs/conventional/per_tile_test.csv` against the same event's LOEO IoU.
- A size-matched control (conventional training capped to the same tile count, or LOEO
  subsampled to 252 tiles) to remove the training-size confound.

## Open questions for Hamad / supervisor

1. **Pakistan in Sen1Floods11 (still open, for the thesis text).** Pakistan has 28
   hand-labelled tiles, so RQ 5.3 must change from "absent from training data" to something
   like "represented by a single small event; the 2022 and 2025 floods are absent". The
   Pakistan LOEO fold (train without Pakistan, test on it) answers how the model does on
   unseen Pakistani flooding.
2. ~~Conventional test set~~: decided 14 Dec (official `test`; Bolivia reported separately).
3. ~~Fixed event-wise split~~: decided 14 Dec (360 / 42 / 44).
4. **Repo visibility.** The GitHub repo is private; Colab clones it with a `GITHUB_TOKEN`
   secret, or Hamad makes the repo public.
5. ~~T4 runtime~~: measured, see "Conventional baseline: first real results".
6. **Demo samples.** The model scores poorly on 2 of the 3 bundled samples (see below).
   Keep them (honest), or re-pick by a stated rule from `per_tile_test.csv`?

## How to continue (for a new Claude session or a group member)

1. Read `CLAUDE.md` (rules), then this file (state).
2. Check `git log --oneline` for the last finished step.
3. Continue with the first step that is not "Done" in the status table.
