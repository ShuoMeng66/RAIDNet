"""RAID-Net: RAID frontend (HIREG) + RIFTER AER backbone + segmentation head."""

from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn

from model.backbone.rifter.builder import build_model
from model.raid.frontend import RAIDFrontend


def _decoder_channels(backbone: nn.Module) -> int:
    head = getattr(backbone, "detail_mask_head", None)
    if isinstance(head, nn.Conv2d):
        return int(head.in_channels)
    return 24


class RAIDNet(nn.Module):
    """x (B,6,H,W) → RAID frontend → RIFTER backbone → logits."""

    def __init__(
        self,
        backbone: nn.Module,
        use_hireg: bool = True,
        hireg_mid: int = 16,
        num_classes: Optional[int] = None,
        frontend: Optional[str] = None,
    ):
        super().__init__()
        self.backbone = backbone
        kind = frontend if frontend is not None else ("hireg" if use_hireg else "none")
        self.frontend = RAIDFrontend(kind=kind, hireg_mid=int(hireg_mid))
        self.use_hireg = self.frontend.enabled
        # Back-compat attribute used by older scripts
        self.hireg = self.frontend.module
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
        x, stats = self.frontend(x)
        self.last_hireg_stats = {k: v.detach() for k, v in stats.items()}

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
        self.frontend.switch_to_deploy()
        if hasattr(self.backbone, "switch_to_deploy"):
            self.backbone.switch_to_deploy()
        return self


def build_raidnet(cfg: dict, device: Optional[torch.device] = None) -> RAIDNet:
    """Build RAID-Net.

    Config keys:
      - ``backbone`` / legacy ``aaai_model``: RIFTER AER factory block
      - ``tie`` / ``raidnet``: ``use_hireg``, ``frontend`` (hireg|none), ``hireg_mid``, ``num_classes``
    """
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
    frontend = tie_cfg.get("frontend")
    use_hireg = bool(tie_cfg.get("use_hireg", True))
    model = RAIDNet(
        backbone=backbone,
        use_hireg=use_hireg,
        hireg_mid=int(tie_cfg.get("hireg_mid", 16)),
        num_classes=nc,
        frontend=frontend,
    )
    if device is not None:
        model = model.to(device)
    return model


# Back-compat aliases
TIEModelWrapper = RAIDNet
build_tie_model = build_raidnet

__all__ = ["RAIDNet", "build_raidnet", "TIEModelWrapper", "build_tie_model"]
