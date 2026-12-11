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
| 1 | Data access: bucket verified, downloader, local sample | In progress |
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

**Local sample on this PC:** 11 tiles, one per event (17.6 MB), in
`data/sen1floods11/` (git-ignored). The full dataset is downloaded only on Colab.

## Open questions for Hamad / supervisor

1. **Pakistan in Sen1Floods11.** Pakistan has 28 hand-labelled tiles. RQ 5.3 must change
   from "absent from training data" to something like "under-represented, and only one
   event; 2022 and 2025 events are absent". With LOEO we can also report the Pakistan
   fold separately (train without Pakistan, test on Pakistan), which directly answers
   how the model does on unseen Pakistani flooding.
2. **Conventional test set.** Should the within-dataset number use only the official
   `test` (90 tiles), or `test` + `bolivia`? Proposed default: official `test` only, with
   Bolivia reported separately, since that is how the Sen1Floods11 paper reports it.

## How to continue (for a new Claude session or a group member)

1. Read `CLAUDE.md` (rules), then this file (state).
2. Check `git log --oneline` for the last finished step.
3. Continue with the first step that is not "Done" in the status table.
