# Flood Extent Mapping from Sentinel-1 SAR with Improved Cross-Region Generalisation

Final-year project (BSCS, NUML Hyderabad). We train a U-Net to segment flood water in
Sentinel-1 radar tiles and measure how much accuracy drops on flood events that were
never seen in training (the **generalisation gap**).

- Project brief and rules: [CLAUDE.md](CLAUDE.md)
- Running log of what was done, decided and found: [docs/PROGRESS.md](docs/PROGRESS.md)

## Repository layout

```
src/            data.py, model.py, train.py, evaluate.py, utils.py   (all logic)
configs/        one YAML per experiment
scripts/        download_data.py (Sen1Floods11 hand-labelled subset)
notebooks/      colab_run.ipynb (thin: clone, install, run src/)
app/            FastAPI web demo (CPU inference)
tests/          pytest
results/        CSVs, summary.md, figures, split manifests
docs/           progress log
```

## Run locally (Windows / CPU: code, smoke tests, demo)

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# Fetch a small sample for smoke tests. Never the full dataset locally.
python scripts/download_data.py --out data/sen1floods11 --sample 11   # one tile per event

python scripts/make_splits.py                       # rebuild results/splits/ (already committed)
python -m pytest -q tests                          # unit tests
python -m src.train --config configs/smoke.yaml    # CPU smoke test (1 epoch, 2 batches)
```

The web demo is documented in [DEMO.md](DEMO.md).

## Run on Google Colab (T4 GPU: real training)

Open `notebooks/colab_run.ipynb` in Colab (Runtime -> Change runtime type -> T4 GPU).
The notebook mounts Google Drive, clones this repo, installs requirements and downloads
the full hand-labelled subset (about 730 MB) to Drive once:

```bash
python scripts/download_data.py --out /content/drive/MyDrive/fyp/data/sen1floods11
```

The download is resumable: re-running it skips files that are already complete.

## Data

Sen1Floods11 v1.1, hand-labelled subset, public on Google Cloud Storage
(`gs://sen1floods11/v1.1/`, read over HTTPS, no account needed):

| What | Bucket path | Count |
|---|---|---|
| Sentinel-1 tiles (VV, VH in dB, 512x512) | `data/flood_events/HandLabeled/S1Hand/` | 446 |
| Hand labels (-1 nodata, 0 dry, 1 water) | `data/flood_events/HandLabeled/LabelHand/` | 446 |
| Official splits | `splits/flood_handlabeled/flood_{train,valid,test,bolivia}_data.csv` | 252 / 89 / 90 / 15 |
