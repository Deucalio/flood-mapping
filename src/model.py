"""U-Net model and the nodata-aware BCE + Dice loss."""

from __future__ import annotations

from pathlib import Path

import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data import NODATA


def build_model(model_cfg: dict) -> nn.Module:
    """U-Net with an (optionally ImageNet-pretrained) encoder.

    in_channels=2 (VV, VH): smp adapts the pretrained 3-channel first convolution to
    2 channels, so the rest of the ImageNet features are still reused.
    Output: one logit per pixel (water vs not water).
    """
    if model_cfg["architecture"].lower() != "unet":
        raise ValueError(f"unsupported architecture: {model_cfg['architecture']}")
    return smp.Unet(
        encoder_name=model_cfg["encoder"],
        encoder_weights=model_cfg.get("encoder_weights"),
        in_channels=model_cfg["in_channels"],
        classes=model_cfg["classes"],
    )


class MaskedBCEDiceLoss(nn.Module):
    """BCE-with-logits + soft Dice on the water class, both ignoring NODATA pixels.

    BCE gives a stable per-pixel gradient; Dice counters the class imbalance (most
    pixels are dry), so the model is not rewarded for predicting "no water" everywhere.
    """

    def __init__(self, bce_weight: float = 1.0, dice_weight: float = 1.0, smooth: float = 1.0):
        super().__init__()
        self.bce_weight, self.dice_weight, self.smooth = bce_weight, dice_weight, smooth

    def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """logits: (B, 1, H, W) float; labels: (B, H, W) int with values -1/0/1."""
        logits = logits.squeeze(1).float()          # loss in float32, also under AMP
        valid = labels != NODATA
        if not valid.any():                         # tile entirely nodata: no signal
            return logits.sum() * 0.0
        target = labels.clamp(min=0).float()        # nodata -> 0, then masked out below

        bce = F.binary_cross_entropy_with_logits(logits[valid], target[valid])

        probs = torch.sigmoid(logits) * valid
        target = target * valid
        intersection = (probs * target).sum()
        dice = 1.0 - (2.0 * intersection + self.smooth) / (probs.sum() + target.sum() + self.smooth)
        return self.bce_weight * bce + self.dice_weight * dice


def load_checkpoint_model(checkpoint_path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    """Rebuild a model from a checkpoint saved by src.train (weights + its config).

    Returns (model in eval mode, config). The encoder is built without downloading
    ImageNet weights: the checkpoint already contains the trained weights.
    """
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model_cfg = dict(cfg["model"], encoder_weights=None)
    model = build_model(model_cfg)
    model.load_state_dict(ckpt["model_state"])
    model.to(device).eval()
    return model, cfg
