"""Tests for the loss (nodata ignored) and the metrics (counts and scores)."""

import math

import torch

from src.data import NODATA
from src.metrics import Counts, confusion_counts, scores, tile_iou
from src.model import MaskedBCEDiceLoss, build_model


def test_loss_ignores_nodata_pixels():
    """Changing the logits of NODATA pixels must not change the loss."""
    loss_fn = MaskedBCEDiceLoss()
    labels = torch.tensor([[[1, 0], [NODATA, NODATA]]])
    a = torch.tensor([[[[3.0, -3.0], [0.0, 0.0]]]])
    b = a.clone()
    b[..., 1, :] = 50.0                      # wildly different, but only on nodata
    assert torch.isclose(loss_fn(a, labels), loss_fn(b, labels))


def test_loss_all_nodata_is_zero_and_differentiable():
    logits = torch.zeros(1, 1, 2, 2, requires_grad=True)
    loss = MaskedBCEDiceLoss()(logits, torch.full((1, 2, 2), NODATA))
    loss.backward()
    assert loss.item() == 0.0


def test_confusion_counts_ignore_nodata():
    label = torch.tensor([[1, 1, 0, 0, NODATA, NODATA]])
    pred = torch.tensor([[1, 0, 1, 0, 1, 0]])
    assert confusion_counts(pred, label) == Counts(tp=1, fp=1, fn=1, tn=1)


def test_scores_known_values():
    s = scores(Counts(tp=6, fp=2, fn=4, tn=100))
    assert math.isclose(s["iou"], 6 / 12)
    assert math.isclose(s["precision"], 6 / 8)
    assert math.isclose(s["recall"], 6 / 10)
    assert math.isclose(s["f1"], 12 / 18)


def test_tile_iou_undefined_without_water():
    assert math.isnan(tile_iou(Counts(tn=10)))


def test_model_output_shape():
    model = build_model({"architecture": "unet", "encoder": "resnet34", "encoder_weights": None,
                         "in_channels": 2, "classes": 1})
    with torch.no_grad():
        out = model(torch.zeros(1, 2, 64, 64))
    assert tuple(out.shape) == (1, 1, 64, 64)
