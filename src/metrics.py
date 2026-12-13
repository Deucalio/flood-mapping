"""Water-class segmentation metrics, computed from TP/FP/FN counts.

Two ways of aggregating, both reported (CLAUDE.md, "Metrics"):
  * aggregate: TP/FP/FN summed over every valid pixel of the whole test set, then
    IoU = TP / (TP + FP + FN). This is the primary number.
  * mean per-tile IoU: IoU per tile, then averaged. Tiles with no water in either the
    label or the prediction have an undefined IoU (0/0) and are left out of the mean;
    how many were left out is reported alongside.
NODATA pixels are excluded from every count.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from src.data import NODATA


@dataclass
class Counts:
    tp: int = 0
    fp: int = 0
    fn: int = 0
    tn: int = 0

    def __add__(self, other: "Counts") -> "Counts":
        return Counts(self.tp + other.tp, self.fp + other.fp, self.fn + other.fn, self.tn + other.tn)


def confusion_counts(pred: torch.Tensor | np.ndarray, label: torch.Tensor | np.ndarray) -> Counts:
    """Counts for binary `pred` (0/1) against `label` (-1/0/1), ignoring NODATA."""
    pred = torch.as_tensor(pred).bool()
    label = torch.as_tensor(label)
    valid = label != NODATA
    truth = label == 1
    return Counts(
        tp=int((pred & truth & valid).sum()),
        fp=int((pred & ~truth & valid).sum()),
        fn=int((~pred & truth & valid).sum()),
        tn=int((~pred & ~truth & valid).sum()),
    )


def _ratio(num: int, den: int) -> float:
    return num / den if den else float("nan")


def scores(c: Counts) -> dict[str, float]:
    """IoU, precision, recall and F1 of the water class."""
    precision = _ratio(c.tp, c.tp + c.fp)
    recall = _ratio(c.tp, c.tp + c.fn)
    return {
        "iou": _ratio(c.tp, c.tp + c.fp + c.fn),
        "precision": precision,
        "recall": recall,
        "f1": _ratio(2 * c.tp, 2 * c.tp + c.fp + c.fn),
    }


def tile_iou(c: Counts) -> float:
    """Per-tile IoU; NaN when the tile has no water in label or prediction."""
    return _ratio(c.tp, c.tp + c.fp + c.fn)
