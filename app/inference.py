"""CPU inference for the web demo: GeoTIFF in -> water mask, PNGs and area in km².

Kept separate from the web layer (app/main.py) so it can be tested and reused
without a server.
"""

from __future__ import annotations

import base64
import io
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rasterio
import rasterio.errors
import torch
from PIL import Image
from rasterio.io import MemoryFile

from src.data import NODATA, prepare_tile
from src.model import load_checkpoint_model

EARTH_RADIUS_M = 6_371_008.8   # mean Earth radius (IUGG), for areas in lat/lon grids
WINDOW = 512                   # the model was trained on 512 x 512 tiles
MAX_PIXELS = 8192 * 8192       # refuse larger uploads: CPU time would be too long for a demo


# ----------------------------------------------------------------------------
# Pixel area from the GeoTIFF's georeferencing
# ----------------------------------------------------------------------------
def pixel_area_m2(transform, crs, height: int) -> np.ndarray:
    """Area of one pixel in m², per row (shape (height, 1); broadcasts over columns).

    * Geographic CRS (degrees, e.g. EPSG:4326, which Sen1Floods11 uses): a pixel spans
      d_lon x d_lat degrees, and its ground area shrinks with latitude. The exact area of
      a cell on a sphere between latitudes phi1 and phi2 is
          R² * d_lon(rad) * |sin(phi2) - sin(phi1)|,
      computed row by row (spherical Earth; differs from the ellipsoid by under 0.5%).
    * Projected CRS in metres (e.g. UTM): every pixel has the same area |a * e|.
    """
    if crs is not None and crs.is_geographic:
        d_lon = math.radians(abs(transform.a))
        rows = np.arange(height + 1)
        lat_edges = np.radians(transform.f + rows * transform.e)   # top edge of each row
        area = EARTH_RADIUS_M**2 * d_lon * np.abs(np.diff(np.sin(lat_edges)))
        return area[:, None]
    if crs is None or not crs.is_projected:
        raise ValueError("the GeoTIFF has no usable CRS, so pixel area cannot be computed")
    unit_factor = crs.linear_units_factor[1] if hasattr(crs, "linear_units_factor") else 1.0
    return np.full((height, 1), abs(transform.a * transform.e) * unit_factor**2)


# ----------------------------------------------------------------------------
# Rendering
# ----------------------------------------------------------------------------
def to_png_base64(rgb: np.ndarray) -> str:
    buffer = io.BytesIO()
    Image.fromarray(rgb).save(buffer, format="PNG", optimize=True)
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def vv_greyscale(image01: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """VV band (already scaled to [0, 1]) as an RGB greyscale image; nodata in dark blue-grey."""
    grey = (image01[0] * 255).astype(np.uint8)
    rgb = np.repeat(grey[:, :, None], 3, axis=2)
    rgb[~valid] = (40, 44, 52)
    return rgb


def overlay(base_rgb: np.ndarray, mask: np.ndarray, colour=(0, 150, 255), alpha: float = 0.6) -> np.ndarray:
    """Blend `colour` over `base_rgb` where `mask` is True."""
    out = base_rgb.astype(np.float32)
    out[mask] = (1 - alpha) * out[mask] + alpha * np.array(colour, dtype=np.float32)
    return out.astype(np.uint8)


# ----------------------------------------------------------------------------
# Predictor
# ----------------------------------------------------------------------------
@dataclass
class TileInput:
    sar_db: np.ndarray      # (2, H, W) VV, VH in dB
    transform: object
    crs: object
    converted_from_linear: bool


def read_geotiff(data: bytes) -> TileInput:
    """Read the first two bands (VV, VH) of an uploaded GeoTIFF.

    Sen1Floods11 tiles are already in dB. If the values look like linear backscatter
    (all finite values >= 0 and median below 1, e.g. raw GRD exports), they are
    converted with 10 * log10, and the response says so.
    """
    try:
        memfile = MemoryFile(data)
        src = memfile.open()
    except rasterio.errors.RasterioIOError:
        raise ValueError("not a readable GeoTIFF") from None
    with memfile, src:
        if src.count < 2:
            raise ValueError(f"expected 2 bands (VV, VH), found {src.count}")
        if src.width * src.height > MAX_PIXELS:
            raise ValueError(f"tile too large for the CPU demo ({src.width} x {src.height})")
        sar = src.read([1, 2]).astype(np.float32)
        if src.nodata is not None and not math.isnan(src.nodata):
            sar[sar == src.nodata] = np.nan
        transform, crs = src.transform, src.crs

    finite = sar[np.isfinite(sar)]
    linear = bool(finite.size > 0 and finite.min() >= 0 and float(np.median(finite)) < 1.0)
    if linear:
        with np.errstate(divide="ignore"):
            sar = 10.0 * np.log10(sar)
        sar[~np.isfinite(sar)] = np.nan
    return TileInput(sar, transform, crs, linear)


class FloodPredictor:
    """Loads a checkpoint saved by src.train once, then predicts tiles on CPU."""

    def __init__(self, checkpoint_path: str | Path):
        self.checkpoint_path = Path(checkpoint_path)
        torch.set_num_threads(max(1, torch.get_num_threads()))
        self.model, self.cfg = load_checkpoint_model(self.checkpoint_path, "cpu")
        self.threshold = float(self.cfg["train"]["threshold"])
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        self.info = {"run_name": self.cfg.get("run_name"), "protocol": self.cfg["protocol"]["name"],
                     "best_epoch": ckpt.get("epoch"), "best_val_iou": ckpt.get("val_iou"),
                     "checkpoint": self.checkpoint_path.name}

    @torch.no_grad()
    def predict_probabilities(self, image01: np.ndarray) -> np.ndarray:
        """Water probability (H, W) for a normalised image (2, H, W) of any size.

        The image is padded (reflect) to a multiple of 512 and predicted window by
        window, matching the 512 x 512 tiles the model was trained on.
        """
        _, h, w = image01.shape
        pad_h, pad_w = (-h) % WINDOW, (-w) % WINDOW
        padded = np.pad(image01, ((0, 0), (0, pad_h), (0, pad_w)), mode="reflect" if min(h, w) > 1 else "edge")
        probs = np.zeros(padded.shape[1:], dtype=np.float32)
        for top in range(0, padded.shape[1], WINDOW):
            for left in range(0, padded.shape[2], WINDOW):
                window = torch.from_numpy(np.ascontiguousarray(padded[None, :, top:top + WINDOW, left:left + WINDOW]))
                probs[top:top + WINDOW, left:left + WINDOW] = torch.sigmoid(self.model(window))[0, 0].numpy()
        return probs[:h, :w]

    def run(self, data: bytes, label_data: bytes | None = None) -> dict:
        """Full demo pipeline for one uploaded GeoTIFF (optionally with its label)."""
        start = time.time()
        tile = read_geotiff(data)
        image01, _, valid = prepare_tile(tile.sar_db, None, self.cfg["data"]["normalisation"])
        water = (self.predict_probabilities(image01) >= self.threshold) & valid

        area = pixel_area_m2(tile.transform, tile.crs, water.shape[0])
        water_km2 = float((water * area).sum() / 1e6)
        valid_km2 = float((valid * area).sum() / 1e6)
        base = vv_greyscale(image01, valid)

        result = {
            "width": int(water.shape[1]), "height": int(water.shape[0]),
            "crs": str(tile.crs) if tile.crs else None,
            "mean_pixel_area_m2": float(np.broadcast_to(area, water.shape)[valid].mean()) if valid.any() else None,
            "water_pixels": int(water.sum()), "valid_pixels": int(valid.sum()),
            "inundated_area_km2": water_km2, "valid_area_km2": valid_km2,
            "water_fraction": float(water.sum() / valid.sum()) if valid.any() else None,
            "converted_from_linear": tile.converted_from_linear,
            "input_png": to_png_base64(base),
            "overlay_png": to_png_base64(overlay(base, water)),
            "model": self.info,
        }

        if label_data is not None:  # bundled samples: show the hand label for comparison
            with MemoryFile(label_data) as memfile, memfile.open() as src:
                label = src.read(1)
            truth = (label == 1) & valid
            scored = (label != NODATA) & valid
            tp = int((water & truth & scored).sum())
            fp = int((water & ~truth & scored).sum())
            fn = int((~water & truth & scored).sum())
            result["ground_truth_png"] = to_png_base64(overlay(base, truth, colour=(0, 200, 120)))
            result["ground_truth_area_km2"] = float((truth * area).sum() / 1e6)
            result["tile_iou"] = tp / (tp + fp + fn) if (tp + fp + fn) else None

        result["seconds"] = round(time.time() - start, 2)
        return result
