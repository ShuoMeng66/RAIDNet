"""Composite Online Hard Mining (OHM) BCE + global Dice loss for RAIDNet."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class OHMConfig:
    """Hyperparameters for top-k hard-pixel BCE + global Dice optimization."""

    enable: bool = True
    keep_ratio: float = 0.25
    min_kept: int = 256
    hard_weight: float = 1.0
    dice_weight: float = 1.0


def ohm_from_dict(cfg_dict: Optional[Dict] = None) -> OHMConfig:
    raw = dict(cfg_dict or {})
    if raw.get("enable") is False:
        return OHMConfig(enable=False)
    known = {f.name for f in OHMConfig.__dataclass_fields__.values()}
    return OHMConfig(**{k: v for k, v in raw.items() if k in known})


def dice_loss_binary(
    logits: torch.Tensor, mask: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    prob = torch.sigmoid(logits)
    num = 2.0 * (prob * mask).sum(dim=(2, 3))
    den = prob.sum(dim=(2, 3)) + mask.sum(dim=(2, 3)) + eps
    return 1.0 - (num / den).mean()


def _select_hard_pixels(pixel_loss: torch.Tensor, cfg: OHMConfig) -> torch.Tensor:
    flat = pixel_loss.reshape(-1)
    n_total = int(flat.numel())
    if n_total == 0:
        return torch.zeros_like(flat, dtype=torch.bool).view_as(pixel_loss)
    keep = min(n_total, max(int(cfg.min_kept), int(round(n_total * float(cfg.keep_ratio)))))
    topk = torch.topk(flat, k=keep, largest=True, sorted=False).indices
    hard = torch.zeros(n_total, device=flat.device, dtype=torch.bool)
    hard[topk] = True
    return hard.view_as(pixel_loss)


class OHMLoss(nn.Module):
    """Hard-pixel binary cross-entropy combined with global soft Dice loss."""

    def __init__(self, cfg: Optional[Union[OHMConfig, Dict]] = None):
        super().__init__()
        self.cfg = cfg if isinstance(cfg, OHMConfig) else ohm_from_dict(cfg)

    def forward(self, logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        mask = mask.float()
        pixel_bce = F.binary_cross_entropy_with_logits(logits, mask, reduction="none")
        if self.cfg.enable:
            hard = _select_hard_pixels(pixel_bce, self.cfg)
            bce = pixel_bce[hard].mean() if hard.any() else pixel_bce.mean()
        else:
            bce = pixel_bce.mean()
        dice = dice_loss_binary(logits, mask)
        return float(self.cfg.hard_weight) * bce + float(self.cfg.dice_weight) * dice


__all__ = ["OHMConfig", "OHMLoss", "ohm_from_dict", "dice_loss_binary"]
