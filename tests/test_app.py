"""Tests for the web demo: pixel-area maths and the API (with a random-weights model)."""

import math

import numpy as np
import pytest
import torch
from rasterio.crs import CRS
from rasterio.transform import from_origin

from app.inference import EARTH_RADIUS_M, pixel_area_m2
from src.model import build_model
from src.utils import REPO_ROOT, load_config


def test_area_one_degree_cell_at_equator():
    """A 1 x 1 degree cell from 0 to 1 degree N: R² * (pi/180) * sin(1 deg)."""
    area = pixel_area_m2(from_origin(0, 1, 1, 1), CRS.from_epsg(4326), 1)
    expected = EARTH_RADIUS_M**2 * math.radians(1) * math.sin(math.radians(1))
    assert math.isclose(area[0, 0], expected, rel_tol=1e-9)
    assert math.isclose(area[0, 0] / 1e6, 12_363, rel_tol=1e-3)     # about 12,363 km²


def test_area_shrinks_with_latitude():
    """At 60 degrees a lat/lon pixel covers about half the ground of one at the equator."""
    res = 8.983e-5                                                   # Sen1Floods11 pixel size
    equator = pixel_area_m2(from_origin(0, res, res, res), CRS.from_epsg(4326), 1)[0, 0]
    sixty = pixel_area_m2(from_origin(0, 60 + res, res, res), CRS.from_epsg(4326), 1)[0, 0]
    assert math.isclose(sixty / equator, 0.5, rel_tol=1e-3)
    assert 99 < equator < 101                                        # about 10 m x 10 m


def test_area_projected_crs_is_constant():
    area = pixel_area_m2(from_origin(500000, 4000000, 10, 10), CRS.from_epsg(32642), 3)  # UTM 42N
    assert np.allclose(area, 100.0)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """API client backed by an untrained model (tests the plumbing, not accuracy)."""
    cfg = load_config(REPO_ROOT / "configs" / "smoke.yaml")
    cfg["run_name"] = "test"
    model = build_model(cfg["model"])
    ckpt = tmp_path / "best.pt"
    torch.save({"model_state": model.state_dict(), "config": cfg, "epoch": 0, "val_iou": 0.0}, ckpt)
    monkeypatch.setenv("FLOOD_CHECKPOINT", str(ckpt))
    import importlib
    import app.main
    importlib.reload(app.main)
    from fastapi.testclient import TestClient
    return TestClient(app.main.app)


def test_api_sample_and_bad_upload(client):
    assert client.get("/api/status").json()["model_loaded"]
    samples = client.get("/api/samples").json()
    assert samples, "bundled samples missing from app/samples/"
    r = client.post(f"/api/samples/{samples[0]['tile_id']}")
    assert r.status_code == 200
    body = r.json()
    assert body["width"] == 512 and body["inundated_area_km2"] >= 0
    assert body["overlay_png"] and body["ground_truth_png"]
    bad = client.post("/api/predict", files={"file": ("x.tif", b"not a tiff", "image/tiff")})
    assert bad.status_code == 400 and "GeoTIFF" in bad.json()["detail"]
