"""Evaluation: score a trained model on a partition, and summarise runs.

Scoring (used by src.train right after training):
    evaluate_partition(model, tile_ids, data_root, cfg, device) -> (aggregate, per_tile)

Summary CLI (results tables, generalisation gap, figures): see main() below.
"""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import Sen1Floods11Dataset
from src.metrics import Counts, confusion_counts, scores, tile_iou


@torch.no_grad()
def predict_batches(model, loader, device, threshold: float, amp: bool):
    """Yield (tile_ids, probabilities (B,H,W) on CPU, labels (B,H,W)) for every batch."""
    model.eval()
    use_amp = amp and device.type == "cuda"
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = model(images)
        yield batch["tile_id"], torch.sigmoid(logits.float()).squeeze(1).cpu(), batch["label"]


def evaluate_loader(model, loader, device, threshold: float = 0.5, amp: bool = True, max_batches: int | None = None):
    """Aggregate and per-tile metrics over a DataLoader.

    Returns (aggregate dict, per-tile DataFrame). The aggregate sums TP/FP/FN over all
    valid pixels; the per-tile table keeps each tile's counts and IoU.
    """
    total, rows = Counts(), []
    for i, (tile_ids, probs, labels) in enumerate(predict_batches(model, loader, device, threshold, amp)):
        if max_batches is not None and i >= max_batches:
            break
        preds = probs >= threshold
        for tile_id, pred, label in zip(tile_ids, preds, labels):
            c = confusion_counts(pred, label)
            total = total + c
            rows.append({"tile_id": tile_id, "tp": c.tp, "fp": c.fp, "fn": c.fn, "tn": c.tn, "iou": tile_iou(c)})

    per_tile = pd.DataFrame(rows)
    aggregate = scores(total)
    ious = per_tile["iou"].dropna() if len(per_tile) else pd.Series(dtype=float)
    aggregate.update({
        "mean_tile_iou": float(ious.mean()) if len(ious) else float("nan"),
        "n_tiles": len(per_tile),
        "n_tiles_iou_undefined": int(per_tile["iou"].isna().sum()) if len(per_tile) else 0,
        "tp": total.tp, "fp": total.fp, "fn": total.fn, "tn": total.tn,
    })
    return aggregate, per_tile


def evaluate_partition(model, tile_ids, data_root, cfg: dict, device, max_batches: int | None = None):
    """Score `model` on the given tiles (no augmentation). See evaluate_loader."""
    dataset = Sen1Floods11Dataset(tile_ids, data_root, cfg["data"]["normalisation"], augment=False)
    loader = DataLoader(dataset, batch_size=cfg["train"]["batch_size"], shuffle=False,
                        num_workers=cfg["train"]["num_workers"], pin_memory=device.type == "cuda")
    start = time.time()
    aggregate, per_tile = evaluate_loader(model, loader, device, cfg["train"]["threshold"], cfg["train"]["amp"], max_batches)
    aggregate["seconds"] = round(time.time() - start, 1)
    return aggregate, per_tile
