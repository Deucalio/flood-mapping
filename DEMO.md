# Web demo: run it on this PC (CPU, offline)

Upload a Sentinel-1 GeoTIFF (band 1 = VV, band 2 = VH, in dB) and get the predicted flood
water as an overlay, plus the inundated area in km². Three sample tiles from the official
Sen1Floods11 **test** split (never used for training) are bundled in `app/samples/` with
their hand labels, so the demo works without internet.

## 1. One-time setup (skip if `.venv` already exists)

Open PowerShell in `d:\FYP\flood-mapping`:

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python -m pip install -r requirements.txt
```

## 2. Put the trained checkpoint in place

1. In Google Drive open `MyDrive/fyp/runs/conventional/`.
2. Download `best.pt` (about 98 MB).
3. Save it as `d:\FYP\flood-mapping\checkpoints\best.pt` (create the `checkpoints` folder).

`checkpoints/` is git-ignored: the weights never go into the repo.
To use a different checkpoint (e.g. a LOEO fold), set `FLOOD_CHECKPOINT` before step 3:

```powershell
$env:FLOOD_CHECKPOINT = "d:\FYP\flood-mapping\checkpoints\loeo_Pakistan_best.pt"
```

## 3. Start the demo

```powershell
cd d:\FYP\flood-mapping
.venv\Scripts\python -m uvicorn app.main:app --port 8000
```

Wait for `Uvicorn running on http://127.0.0.1:8000`, then open **http://127.0.0.1:8000** in a
browser. Stop it with `Ctrl+C` in the PowerShell window.

## 4. Using it

- Click a sample button (e.g. **Pakistan #849790**) to see input | prediction | hand label,
  the predicted area, the hand-labelled area and the IoU for that tile.
- Or drag a GeoTIFF onto the upload box (any `*_S1Hand.tif` from Sen1Floods11 works; you can
  pick one of the files in `app/samples/` to show the upload path).
- The status line under the upload box says which checkpoint is loaded. If it shows
  "No checkpoint at …", step 2 was missed.

## How the area is computed (for questions from the committee)

Area = number of predicted water pixels x the ground area of each pixel. The pixel size comes
from the GeoTIFF's own georeferencing (its affine transform), not from a fixed 10 m:

- Sen1Floods11 tiles are in EPSG:4326 (latitude/longitude), so a pixel is a fixed size *in
  degrees* and covers less ground the further it is from the equator. Each row's pixel area is
  `R² x d_lon x |sin(lat_top) - sin(lat_bottom)|` (exact for a spherical Earth, R = 6,371,008.8 m;
  within about 0.5 % of the ellipsoid).
- Projected tiles in metres (e.g. UTM) use `|pixel width x pixel height|` directly.
- Nodata pixels (missing radar) are excluded from both the water and the valid area.
- If an upload looks like linear backscatter rather than dB, it is converted with 10 x log10
  and the page says so.

## Troubleshooting

| Problem | Fix |
|---|---|
| `No checkpoint at ...` | Do step 2; the file must be named `best.pt` in `checkpoints\`. |
| Port 8000 already in use | Use `--port 8001` and open http://127.0.0.1:8001 |
| `ModuleNotFoundError` | Run the command from `d:\FYP\flood-mapping`, using `.venv\Scripts\python`. |
| Upload error "expected 2 bands" | The file needs VV and VH as bands 1 and 2. |
