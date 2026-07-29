"""RAID-Net: HIREG front-end → dual-stream backbone → segmentation head."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from model.module.hireg import HybridIREnhanceGate
from model.module.builder import build_model


def _decoder_channels(backbone: nn.Module) -> int:
    head = getattr(backbone, "detail_mask_head", None)
    if isinstance(head, nn.Conv2d):
        return int(head.in_channels)
    return 24


class RAIDNet(nn.Module):
    """x (B,6,H,W) → HIREG → backbone → logits (1-ch binary or nc multiclass)."""

    def __init__(
        self,
        backbone: nn.Module,
        use_hireg: bool = True,
        hireg_mid: int = 16,
        num_classes: Optional[int] = None,
    ):
        super().__init__()
        self.backbone = backbone
        self.use_hireg = bool(use_hireg)
        self.hireg = HybridIREnhanceGate(channels=3, mid=int(hireg_mid)) if self.use_hireg else None
        self.num_classes = int(num_classes) if num_classes is not None else 1
        self.last_hireg_stats: Dict[str, Any] = {}
        if self.num_classes > 1:
            c1 = _decoder_channels(backbone)
            mid = max(c1, 32)
            self.cls_head = nn.Sequential(
                nn.Conv2d(c1 * 2, mid, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(mid),
                nn.GELU(),
                nn.Conv2d(mid, self.num_classes, kernel_size=1),
            )
        else:
            self.cls_head = None

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        if self.hireg is not None:
            x, stats = self.hireg(x)
            self.last_hireg_stats = {k: v.detach() for k, v in stats.items()}
        else:
            self.last_hireg_stats = {}

        if self.cls_head is not None and hasattr(self.backbone, "forward_features"):
            detail_feat, stable_feat = self.backbone.forward_features(x)
            fused = torch.cat([detail_feat, stable_feat], dim=1)
            logits = self.cls_head(fused)
            if return_aux:
                return logits, {"hireg": self.last_hireg_stats, "fused_feat": fused.detach()}
            return logits

        if return_aux and hasattr(self.backbone, "forward"):
            try:
                out = self.backbone(x, return_aux=True)
            except TypeError:
                out = self.backbone(x)
        else:
            out = self.backbone(x)

        logits = out
        aux = None
        if isinstance(out, (tuple, list)):
            logits, aux = out[0], (out[1] if len(out) > 1 else None)
        elif isinstance(out, dict):
            logits = out.get("logits", out.get("pred"))
            aux = out

        if return_aux:
            return logits, {"hireg": self.last_hireg_stats, "backbone_aux": aux}
        return logits

    def switch_to_deploy(self):
        if self.hireg is not None and hasattr(self.hireg, "switch_to_deploy"):
            self.hireg.switch_to_deploy()
        if hasattr(self.backbone, "switch_to_deploy"):
            self.backbone.switch_to_deploy()
        return self


def build_raidnet(cfg: dict, device: Optional[torch.device] = None) -> RAIDNet:
    backbone_cfg = dict(cfg.get("backbone", cfg.get("aaai_model", cfg.get("model", {}))))
    if not backbone_cfg.get("factory") and isinstance(cfg.get("backbone"), dict):
        backbone_cfg = dict(cfg["backbone"])
    if not backbone_cfg:
        backbone_cfg = dict(cfg)
    backbone = build_model(backbone_cfg)
    tie_cfg = cfg.get("tie", cfg.get("raidnet", {}))
    nc = tie_cfg.get("num_classes")
    if nc is None:
        nc = cfg.get("dataset", {}).get("num_classes") or cfg.get("nc", 1)
    use_hireg = bool(tie_cfg.get("use_hireg", True))
    model = RAIDNet(
        backbone=backbone,
        use_hireg=use_hireg,
        hireg_mid=int(tie_cfg.get("hireg_mid", 16)),
        num_classes=nc,
    )
    if device is not None:
        model = model.to(device)
    return model


# Back-compat aliases
TIEModelWrapper = RAIDNet
build_tie_model = build_raidnet

__all__ = ["RAIDNet", "build_raidnet", "TIEModelWrapper", "build_tie_model"]
