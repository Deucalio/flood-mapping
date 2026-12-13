"""Sen1Floods11 hand-labelled data: tile reading, normalisation, splits, Dataset.

Two split protocols are kept strictly apart (see CLAUDE.md, "Split rule"):

* CONVENTIONAL: the official Sen1Floods11 train/valid/test CSVs. Tiles from the same
  flood event appear in every partition, so this measures *within-dataset* accuracy.
  It is the only place a non-event-wise split is allowed.
* EVENT-WISE: every event lies entirely in one partition.
    - one fixed split with the events listed in the config, and
    - leave-one-event-out (LOEO) folds: test on one event, validate on another,
      train on the rest.

A split is stored as a *manifest*: a table with one row per tile and the columns
`tile_id, event, partition`. Manifests are written to results/splits/ so every run
can be reproduced from the exact list of tiles it used.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import torch
from torch.utils.data import Dataset

from src.utils import event_of, label_path, s1_path, tile_id_from_filename

NODATA = -1  # label value for "no data"; ignored in the loss and in every metric
OFFICIAL_SPLITS = ("train", "valid", "test", "bolivia")


# ----------------------------------------------------------------------------
# Reading and normalising one tile
# ----------------------------------------------------------------------------
def normalise_sar(sar_db: np.ndarray, vv_range: tuple[float, float], vh_range: tuple[float, float]) -> np.ndarray:
    """Clip each band to its dB range and scale it to [0, 1].

    sar_db: float array (2, H, W), band 0 = VV, band 1 = VH, in dB. NaNs must already
    be filled. Values outside the range are clipped, so outliers (e.g. +30 dB corner
    reflectors in cities) cannot dominate the input.
    """
    out = np.empty_like(sar_db, dtype=np.float32)
    for band, (low, high) in enumerate((vv_range, vh_range)):
        out[band] = (np.clip(sar_db[band], low, high) - low) / (high - low)
    return out


def prepare_tile(sar_db: np.ndarray, label: np.ndarray | None, norm_cfg: dict) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """Turn a raw tile into model input.

    Returns (image, label, valid_mask):
      image       float32 (2, H, W) in [0, 1]
      label       int64 (H, W) with NODATA wherever the label or the SAR is missing
      valid_mask  bool (H, W), True where both SAR bands are finite
    Pixels with a NaN in VV or VH are treated as nodata (decision recorded in
    docs/PROGRESS.md): they are filled with the band minimum so the network sees a
    finite value, and their label is set to NODATA so they are never scored.
    """
    vv_range, vh_range = tuple(norm_cfg["vv_range"]), tuple(norm_cfg["vh_range"])
    sar_db = sar_db.astype(np.float32, copy=True)
    valid_mask = np.isfinite(sar_db).all(axis=0)
    for band, (low, _) in enumerate((vv_range, vh_range)):
        sar_db[band][~np.isfinite(sar_db[band])] = low
    image = normalise_sar(sar_db, vv_range, vh_range)

    if label is not None:
        label = label.astype(np.int64, copy=True)
        label[~valid_mask] = NODATA
    return image, label, valid_mask


def read_tile(data_root: str | Path, tile_id: str) -> tuple[np.ndarray, np.ndarray]:
    """Read the raw SAR (2, H, W, dB) and label (H, W) of one tile."""
    with rasterio.open(s1_path(data_root, tile_id)) as src:
        sar = src.read().astype(np.float32)
    with rasterio.open(label_path(data_root, tile_id)) as src:
        label = src.read(1)
    return sar, label


# ----------------------------------------------------------------------------
# Augmentation (training only)
# ----------------------------------------------------------------------------
def augment_basic(image: np.ndarray, label: np.ndarray, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Baseline augmentation: random flips and 90-degree rotations.

    These do not change pixel values, so they add no artificial radar signal; the
    same transform is applied to the image and its label.
    """
    if rng.random() < 0.5:
        image, label = image[:, :, ::-1], label[:, ::-1]
    if rng.random() < 0.5:
        image, label = image[:, ::-1, :], label[::-1, :]
    k = int(rng.integers(4))
    if k:
        image, label = np.rot90(image, k, axes=(1, 2)), np.rot90(label, k, axes=(0, 1))
    return np.ascontiguousarray(image), np.ascontiguousarray(label)


# ----------------------------------------------------------------------------
# Dataset
# ----------------------------------------------------------------------------
class Sen1Floods11Dataset(Dataset):
    """Tiles of one partition of a manifest.

    Each item is a dict: image float32 (2, H, W), label int64 (H, W), tile_id str.
    """

    def __init__(self, tile_ids: list[str], data_root: str | Path, norm_cfg: dict, augment: bool = False, seed: int = 0):
        self.tile_ids = list(tile_ids)
        self.data_root = Path(data_root)
        self.norm_cfg = norm_cfg
        self.augment = augment
        self.seed = seed
        self.epoch = 0  # set by the training loop so augmentation differs per epoch

    def __len__(self) -> int:
        return len(self.tile_ids)

    def __getitem__(self, index: int) -> dict:
        tile_id = self.tile_ids[index]
        sar, label = read_tile(self.data_root, tile_id)
        image, label, _ = prepare_tile(sar, label, self.norm_cfg)
        if self.augment:
            # Seeded per (run seed, epoch, tile): reproducible regardless of worker count.
            rng = np.random.default_rng([self.seed, self.epoch, index])
            image, label = augment_basic(image, label, rng)
        return {"image": torch.from_numpy(image), "label": torch.from_numpy(label), "tile_id": tile_id}


# ----------------------------------------------------------------------------
# Split manifests
# ----------------------------------------------------------------------------
def _manifest(rows: list[tuple[str, str]]) -> pd.DataFrame:
    """Build a manifest from (tile_id, partition) pairs, sorted for stable output."""
    df = pd.DataFrame(rows, columns=["tile_id", "partition"])
    df.insert(1, "event", df["tile_id"].map(event_of))
    return df.sort_values(["partition", "tile_id"]).reset_index(drop=True)


def read_official_splits(splits_dir: str | Path) -> pd.DataFrame:
    """CONVENTIONAL manifest from the official flood_{train,valid,test,bolivia}_data.csv.

    Each CSV row is "<tile>_S1Hand.tif,<tile>_LabelHand.tif"; the files have no header.
    """
    rows = []
    for partition in OFFICIAL_SPLITS:
        with open(Path(splits_dir) / f"flood_{partition}_data.csv", newline="") as f:
            rows += [(tile_id_from_filename(r[0]), partition) for r in csv.reader(f) if r]
    manifest = _manifest(rows)
    if manifest["tile_id"].duplicated().any():
        raise ValueError("a tile appears in more than one official split")
    return manifest


def eventwise_manifest(all_tiles: list[str], valid_events: list[str], test_events: list[str]) -> pd.DataFrame:
    """Fixed EVENT-WISE split: listed events go to valid/test, all others to train."""
    overlap = set(valid_events) & set(test_events)
    if overlap:
        raise ValueError(f"events in both valid and test: {sorted(overlap)}")
    known = {event_of(t) for t in all_tiles}
    unknown = (set(valid_events) | set(test_events)) - known
    if unknown:
        raise ValueError(f"unknown events: {sorted(unknown)}")

    def partition_of(tile: str) -> str:
        event = event_of(tile)
        return "valid" if event in valid_events else "test" if event in test_events else "train"

    return _manifest([(t, partition_of(t)) for t in all_tiles])


def loeo_validation_event(events: list[str], test_event: str) -> str:
    """Deterministic validation event for a LOEO fold: the next event alphabetically
    after the held-out one, wrapping around (e.g. Pakistan -> Paraguay, USA -> Bolivia)."""
    ordered = sorted(events)
    return ordered[(ordered.index(test_event) + 1) % len(ordered)]


def loeo_manifest(all_tiles: list[str], test_event: str) -> pd.DataFrame:
    """LOEO fold: test = `test_event`, valid = the next event, train = the other nine."""
    events = sorted({event_of(t) for t in all_tiles})
    valid_event = loeo_validation_event(events, test_event)
    return eventwise_manifest(all_tiles, valid_events=[valid_event], test_events=[test_event])


def partition_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """Event x partition tile counts (with totals): shows leakage at a glance."""
    table = pd.crosstab(manifest["event"], manifest["partition"], margins=True, margins_name="Total")
    order = [p for p in ("train", "valid", "test", "bolivia") if p in table.columns] + ["Total"]
    return table[order]


def events_shared_between_partitions(manifest: pd.DataFrame) -> dict[str, list[str]]:
    """Events that appear in more than one partition (empty dict = event-wise clean)."""
    parts = manifest.groupby("event")["partition"].unique()
    return {event: sorted(p) for event, p in parts.items() if len(p) > 1}


def load_manifest(path: str | Path, data_root: str | Path | None = None, drop_missing: bool = False) -> pd.DataFrame:
    """Read a manifest CSV. With drop_missing, keep only tiles whose files exist under
    data_root (used by the local CPU smoke test, which has a handful of tiles)."""
    manifest = pd.read_csv(path)
    if drop_missing:
        if data_root is None:
            raise ValueError("drop_missing needs data_root")
        present = manifest["tile_id"].map(lambda t: s1_path(data_root, t).exists() and label_path(data_root, t).exists())
        manifest = manifest[present].reset_index(drop=True)
    return manifest
