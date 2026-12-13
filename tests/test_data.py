"""Tests for the data pipeline: split integrity, nodata masking, shapes and dtypes.

Split tests use the committed manifests in results/splits/ (no imagery needed).
Tile tests use synthetic arrays, plus a real local tile when one is available.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import (
    NODATA,
    Sen1Floods11Dataset,
    augment_basic,
    eventwise_manifest,
    events_shared_between_partitions,
    loeo_manifest,
    prepare_tile,
)
from src.utils import REPO_ROOT, load_config

SPLITS_DIR = REPO_ROOT / "results" / "splits"
DATA_ROOT = REPO_ROOT / "data" / "sen1floods11"
CFG = load_config(REPO_ROOT / "configs" / "base.yaml")
NORM = CFG["data"]["normalisation"]
EVENTWISE_MANIFESTS = ["eventwise.csv"] + [f"loeo_{e}.csv" for e in CFG["splits"]["loeo_order"]]


# ----------------------------------------------------------------------------
# Split manifests
# ----------------------------------------------------------------------------
@pytest.mark.parametrize("name", EVENTWISE_MANIFESTS)
def test_no_event_in_two_partitions(name):
    manifest = pd.read_csv(SPLITS_DIR / name)
    assert events_shared_between_partitions(manifest) == {}


@pytest.mark.parametrize("name", ["conventional.csv"] + EVENTWISE_MANIFESTS)
def test_every_tile_exactly_once(name):
    manifest = pd.read_csv(SPLITS_DIR / name)
    assert len(manifest) == 446
    assert manifest["tile_id"].is_unique


def test_loeo_fold_holds_out_exactly_one_event():
    for event in CFG["splits"]["loeo_order"]:
        manifest = pd.read_csv(SPLITS_DIR / f"loeo_{event}.csv")
        assert set(manifest.loc[manifest.partition == "test", "event"]) == {event}
        assert manifest.loc[manifest.partition == "valid", "event"].nunique() == 1
        assert event not in set(manifest.loc[manifest.partition == "train", "event"])


def test_conventional_split_mixes_events():
    """The conventional protocol is *expected* to leak: documents why it inflates IoU."""
    manifest = pd.read_csv(SPLITS_DIR / "conventional.csv")
    assert len(events_shared_between_partitions(manifest)) > 0


def test_eventwise_rejects_overlapping_events():
    tiles = ["A_1", "A_2", "B_1", "C_1"]
    with pytest.raises(ValueError):
        eventwise_manifest(tiles, valid_events=["A"], test_events=["A"])


def test_loeo_manifest_on_synthetic_tiles():
    tiles = ["A_1", "A_2", "B_1", "C_1", "C_2"]
    m = loeo_manifest(tiles, "B")
    assert set(m.loc[m.partition == "test", "tile_id"]) == {"B_1"}
    assert set(m.loc[m.partition == "valid", "event"]) == {"C"}   # next event after B
    assert set(m.loc[m.partition == "train", "event"]) == {"A"}


# ----------------------------------------------------------------------------
# Tile preparation
# ----------------------------------------------------------------------------
def synthetic_tile(h=8, w=8):
    rng = np.random.default_rng(0)
    sar = rng.uniform(-40, 10, size=(2, h, w)).astype(np.float32)
    label = rng.integers(-1, 2, size=(h, w)).astype(np.int16)
    return sar, label


def test_prepare_tile_shapes_dtypes_and_range():
    sar, label = synthetic_tile()
    image, lab, valid = prepare_tile(sar, label, NORM)
    assert image.shape == (2, 8, 8) and image.dtype == np.float32
    assert lab.shape == (8, 8) and lab.dtype == np.int64
    assert valid.dtype == bool
    assert image.min() >= 0.0 and image.max() <= 1.0


def test_nan_sar_pixels_become_nodata():
    sar, label = synthetic_tile()
    label[:] = 1                    # every pixel labelled water...
    sar[0, 2, 3] = np.nan           # ...but VV missing here
    sar[1, 5, 5] = np.nan           # ...and VH missing here
    image, lab, valid = prepare_tile(sar, label, NORM)
    assert lab[2, 3] == NODATA and lab[5, 5] == NODATA
    assert not valid[2, 3] and not valid[5, 5]
    assert np.isfinite(image).all()
    assert (lab == 1).sum() == 64 - 2


def test_existing_nodata_labels_are_kept():
    sar, label = synthetic_tile()
    image, lab, _ = prepare_tile(sar, label, NORM)
    assert np.array_equal(lab == NODATA, label == NODATA)


def test_normalisation_endpoints():
    sar = np.array([[[-23.0, 0.0, -50.0, 5.0]], [[-28.0, -5.0, -60.0, 0.0]]], dtype=np.float32)
    image, _, _ = prepare_tile(sar, None, NORM)
    np.testing.assert_allclose(image[0, 0], [0.0, 1.0, 0.0, 1.0])
    np.testing.assert_allclose(image[1, 0], [0.0, 1.0, 0.0, 1.0])


def test_augmentation_keeps_image_and_label_aligned():
    image = np.arange(2 * 4 * 4, dtype=np.float32).reshape(2, 4, 4)
    label = image[0].astype(np.int64)            # label equal to band 0 -> must stay equal
    for seed in range(8):
        img_aug, lab_aug = augment_basic(image, label, np.random.default_rng(seed))
        assert np.array_equal(img_aug[0].astype(np.int64), lab_aug)


# ----------------------------------------------------------------------------
# Dataset on a real tile (skipped when no local sample is present)
# ----------------------------------------------------------------------------
def local_tiles():
    return sorted(p.name.replace("_S1Hand.tif", "") for p in (DATA_ROOT / "S1Hand").glob("*_S1Hand.tif"))


@pytest.mark.skipif(not local_tiles(), reason="no local sample tiles (run scripts/download_data.py --sample 11)")
def test_dataset_item_on_real_tile():
    ds = Sen1Floods11Dataset(local_tiles()[:2], DATA_ROOT, NORM, augment=True, seed=1)
    item = ds[0]
    assert tuple(item["image"].shape) == (2, 512, 512)
    assert str(item["image"].dtype) == "torch.float32"
    assert tuple(item["label"].shape) == (512, 512)
    assert str(item["label"].dtype) == "torch.int64"
    assert set(np.unique(item["label"].numpy())) <= {NODATA, 0, 1}
