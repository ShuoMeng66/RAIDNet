#!/usr/bin/env python3
"""Lightweight self-checks (no GPU required)."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO))


def test_hireg_and_fft():
    from model.module.hireg import HybridIREnhanceGate, _FFTResidual

    m = HybridIREnhanceGate(channels=3, mid=8)
    x = torch.randn(2, 6, 63, 65)
    y, stats = m(x)
    assert y.shape == x.shape
    branch = _FFTResidual(channels=1, mid=4, radius_ratio=0.25)
    const = torch.ones(1, 1, 64, 64)
    low, high = branch._split(const)
    assert low.pow(2).mean().item() > high.pow(2).mean().item() * 10
    print("OK hireg/fft")


def test_loss():
    from utils.loss import bce_dice_binary, ce_dice_multiclass

    logits = torch.randn(2, 1, 16, 16)
    mask = (torch.rand(2, 1, 16, 16) > 0.5).float()
    loss = bce_dice_binary(logits, mask)
    assert float(loss) == float(loss)
    mc = torch.randn(2, 5, 16, 16)
    y = torch.randint(0, 5, (2, 16, 16))
    loss2 = ce_dice_multiclass(mc, y, 5)
    assert float(loss2) == float(loss2)
    print("OK loss")


def test_build_raidnet_smoke():
    from model.model import build_raidnet

    cfg = {
        "backbone": {
            "factory": "make_budgeted_event_aer_calibrated",
            "channels": [24, 48, 96, 192],
            "bottleneck_channels": 384,
            "fusion_mode": "conflict_guided",
            "use_evidence_routing": True,
            "use_reparam": True,
            "use_fit_conv": True,
            "detail_conv_type": "rgb_detail_fit_conv",
            "stable_conv_type": "ir_thermal_fit_conv",
        },
        "tie": {"use_hireg": True, "hireg_mid": 8, "num_classes": 1},
    }
    model = build_raidnet(cfg, device=torch.device("cpu"))
    model.eval()
    with torch.no_grad():
        out = model(torch.randn(1, 6, 64, 64))
    assert out.shape[1] == 1
    print("OK build_raidnet", tuple(out.shape))


if __name__ == "__main__":
    test_hireg_and_fft()
    test_loss()
    test_build_raidnet_smoke()
    print("ALL SELF-CHECKS PASSED")
