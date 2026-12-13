"""Shared helpers: config loading, seeding, tile naming, small I/O utilities."""

from __future__ import annotations

import copy
import json
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
def deep_update(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base` (override wins)."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_update(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_config(path: str | Path) -> dict:
    """Load a YAML config, resolving an optional `inherit: other.yaml` chain.

    Every experiment config inherits from `configs/base.yaml` and overrides only
    the one variable that experiment changes, so runs stay comparable.
    """
    path = Path(path)
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    parent = cfg.pop("inherit", None)
    if parent:
        cfg = deep_update(load_config(path.parent / parent), cfg)
    return cfg


def save_yaml(obj: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def save_json(obj: Any, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


# ----------------------------------------------------------------------------
# Reproducibility
# ----------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    """Fix every random number generator we use (Python, NumPy, PyTorch)."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    # Deterministic convolutions: slightly slower, but reruns give the same numbers.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    """DataLoader worker init: derive each worker's seed from the torch seed."""
    import torch

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# ----------------------------------------------------------------------------
# Tile naming
# ----------------------------------------------------------------------------
def tile_id_from_filename(filename: str) -> str:
    """'Bolivia_103757_S1Hand.tif' -> 'Bolivia_103757'."""
    event, number = Path(filename).name.split("_")[:2]
    return f"{event}_{number}"


def event_of(tile_id: str) -> str:
    """The flood event is the prefix before the first underscore ('Sri-Lanka_1' -> 'Sri-Lanka')."""
    return tile_id.split("_", 1)[0]


def s1_path(data_root: str | Path, tile_id: str) -> Path:
    return Path(data_root) / "S1Hand" / f"{tile_id}_S1Hand.tif"


def label_path(data_root: str | Path, tile_id: str) -> Path:
    return Path(data_root) / "LabelHand" / f"{tile_id}_LabelHand.tif"
