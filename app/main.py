"""FastAPI web demo: upload a Sentinel-1 tile, get a flood mask and the inundated area.

Run from the repo root (see DEMO.md):
    python -m uvicorn app.main:app --port 8000
Checkpoint: env var FLOOD_CHECKPOINT, default checkpoints/best.pt.

Endpoints
    GET  /                       the single-page frontend (app/static/index.html)
    GET  /api/status             is a model loaded? which checkpoint?
    GET  /api/samples            bundled sample tiles
    POST /api/predict            multipart upload "file" (GeoTIFF, bands VV, VH) -> JSON
    POST /api/samples/{tile_id}  run a bundled sample (also returns its hand label)
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.inference import FloodPredictor
from src.utils import REPO_ROOT

APP_DIR = Path(__file__).resolve().parent
SAMPLES_DIR = APP_DIR / "samples"
CHECKPOINT = Path(os.environ.get("FLOOD_CHECKPOINT", REPO_ROOT / "checkpoints" / "best.pt"))
MAX_UPLOAD_BYTES = 300 * 1024 * 1024

app = FastAPI(title="Flood extent mapping demo", version="0.1")
app.mount("/static", StaticFiles(directory=APP_DIR / "static"), name="static")


def load_predictor() -> tuple[FloodPredictor | None, str | None]:
    """Load the model once at start-up; keep the error to show it in the page."""
    if not CHECKPOINT.exists():
        return None, f"No checkpoint at {CHECKPOINT}. See DEMO.md, step 2."
    try:
        return FloodPredictor(CHECKPOINT), None
    except Exception as exc:  # corrupt / incompatible checkpoint
        return None, f"Could not load {CHECKPOINT}: {exc}"


PREDICTOR, LOAD_ERROR = load_predictor()


def require_predictor() -> FloodPredictor:
    if PREDICTOR is None:
        raise HTTPException(status_code=503, detail=LOAD_ERROR)
    return PREDICTOR


def sample_ids() -> list[str]:
    return sorted(p.name.replace("_S1Hand.tif", "") for p in SAMPLES_DIR.glob("*_S1Hand.tif"))


@app.get("/")
def index() -> FileResponse:
    return FileResponse(APP_DIR / "static" / "index.html")


@app.get("/api/status")
def status() -> dict:
    return {"model_loaded": PREDICTOR is not None, "error": LOAD_ERROR,
            "model": PREDICTOR.info if PREDICTOR else None}


@app.get("/api/samples")
def samples() -> list[dict]:
    return [{"tile_id": t, "event": t.split("_", 1)[0]} for t in sample_ids()]


@app.post("/api/predict")
async def predict(file: UploadFile = File(...)) -> dict:
    predictor = require_predictor()
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="file larger than 300 MB")
    try:
        result = predictor.run(data)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:  # not a readable GeoTIFF, etc.
        raise HTTPException(status_code=400, detail=f"could not process {file.filename}: {exc}")
    result["filename"] = file.filename
    return result


@app.post("/api/samples/{tile_id}")
def predict_sample(tile_id: str) -> dict:
    predictor = require_predictor()
    if tile_id not in sample_ids():
        raise HTTPException(status_code=404, detail=f"unknown sample {tile_id}")
    s1 = (SAMPLES_DIR / f"{tile_id}_S1Hand.tif").read_bytes()
    label_file = SAMPLES_DIR / f"{tile_id}_LabelHand.tif"
    result = predictor.run(s1, label_file.read_bytes() if label_file.exists() else None)
    result["filename"] = f"{tile_id}_S1Hand.tif"
    return result
