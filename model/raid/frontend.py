"""RAID-Net frontend API (novelty modules relative to RIFTER-Net backbone)."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from model.raid.hireg import HIREG, HybridIREnhanceGate


class RAIDFrontend(nn.Module):
    """Unified frontend wrapper: ``hireg`` or identity passthrough."""

    def __init__(self, kind: str = "hireg", hireg_mid: int = 16):
        super().__init__()
        kind = str(kind or "none").lower()
        self.kind = kind
        if kind in {"hireg", "hybrid_ir_enhance_gate"}:
            self.module: Optional[nn.Module] = HybridIREnhanceGate(channels=3, mid=int(hireg_mid))
        elif kind in {"none", "identity", "off", "false", "0"}:
            self.module = None
        else:
            raise ValueError(f"Unknown RAID frontend '{kind}' (use hireg|none)")

    @property
    def enabled(self) -> bool:
        return self.module is not None

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.module is None:
            return x, {}
        out, stats = self.module(x)
        return out, stats

    def switch_to_deploy(self):
        if self.module is not None and hasattr(self.module, "switch_to_deploy"):
            self.module.switch_to_deploy()
        return self


__all__ = ["RAIDFrontend", "HybridIREnhanceGate", "HIREG"]
