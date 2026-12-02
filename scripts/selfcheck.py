#!/usr/bin/env python3
"""Structural and checkpoint-layout self-checks for RAIDNet."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import yaml

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))


def _load_yaml(relative_path: str) -> dict:
    with (_REPO / relative_path).open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def _forward(model: torch.nn.Module, size: int = 32):
    model.eval()
    with torch.no_grad():
        logits, aux = model(torch.randn(1, 6, size, size), return_aux=True)
    assert logits.shape == (1, 1, size, size), tuple(logits.shape)
    assert isinstance(aux, dict)
    return logits, aux


def test_public_aliases():
    from model.backbone.dis.dis import (
        AERBlock,
        AERModel,
        CrackLayerRefineBlock,
        DLSC,
        DLSCConv2d,
        DualInspectionStream,
        FiTConv2d,
        HDR,
        SRA,
        SensorReliabilityArbiter,
    )

    assert DualInspectionStream is AERModel
    assert DLSC is FiTConv2d is DLSCConv2d
    assert SRA is AERBlock is SensorReliabilityArbiter
    assert HDR is CrackLayerRefineBlock
    print("OK public aliases: DIS/DLSC/SRA/HDR -> native classes")


def test_final_config():
    from model.model import build_raidnet

    cfg = _load_yaml("config/main/A4_full.yaml")
    model = build_raidnet(cfg, device=torch.device("cpu"))
    params = sum(p.numel() for p in model.parameters())
    assert params == 26029662, f"Expected 26029662 parameters, got {params}"
    assert model.backbone.use_fit_conv is True
    assert model.backbone.use_evidence_routing is True
    assert model.backbone.use_crack_layer_refine is True
    assert model.backbone.crack_layer_refine_levels == {2, 3}
    logits, aux = _forward(model)
    fusion_stats = aux["backbone_aux"].get("fusion_stats")
    assert isinstance(fusion_stats, list) and len(fusion_stats) == 3
    print(
        f"OK final config: shape={tuple(logits.shape)} params={params} sra_levels={len(fusion_stats)}"
    )


def test_checkpoint_layouts():
    from model.model import build_raidnet, load_raid_state_dict

    cfg = _load_yaml("config/main/A4_full.yaml")
    source = build_raidnet(cfg, device=torch.device("cpu"))
    state = source.state_dict()

    layouts = {
        "wrapped": state,
        "ddp_wrapped": {f"module.{key}": value for key, value in state.items()},
        "native": {
            key[len("backbone.") :] if key.startswith("backbone.") else key: value
            for key, value in state.items()
        },
        "native_ddp": {
            f"module.{key[len('backbone.'):] if key.startswith('backbone.') else key}": value
            for key, value in state.items()
        },
    }
    for name, layout in layouts.items():
        target = build_raidnet(cfg, device=torch.device("cpu"))
        missing, unexpected = load_raid_state_dict(target, layout, strict=True)
        assert not missing and not unexpected, (name, missing, unexpected)
    print("OK checkpoint layouts:", ", ".join(layouts))


def test_native_factory_parity():
    from model.backbone.dis.builder import _native_kwargs
    from model.backbone.dis.dis import make_dis_calibrated

    native = make_dis_calibrated()
    translated = type(native)(**_native_kwargs({}, "dis_calibrated"))
    native_state = native.state_dict()
    translated_state = translated.state_dict()
    assert list(native_state) == list(translated_state)
    for key in native_state:
        assert native_state[key].shape == translated_state[key].shape, key
    print("OK native factory parity:", len(native_state), "state entries")


def main():
    test_public_aliases()
    test_final_config()
    test_checkpoint_layouts()
    test_native_factory_parity()
    print("ALL SELF-CHECKS PASSED")


if __name__ == "__main__":
    main()
