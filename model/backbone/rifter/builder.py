"""Build RIFTER-Net AER backbone used by RAID-Net.

``aaai_model`` in YAML is a legacy alias for the RIFTER backbone block.
"""

from __future__ import annotations

from model.backbone.rifter.aer import (
    AERModel,
    make_budgeted_event_aer,
    make_budgeted_event_aer_calibrated,
)

# Canonical factory name for RAID configs
RIFTER_BEAER_CALIBRATED = "rifter_beaer_calibrated"
_FACTORY_ALIASES = {
    "rifter_beaer_calibrated": "make_budgeted_event_aer_calibrated",
    "rifter_beaer": "make_budgeted_event_aer",
    "build_backbone": "make_budgeted_event_aer_calibrated",
}


def build_model(cfg: dict):
    """Construct backbone from yaml ``backbone:`` / legacy ``aaai_model:`` block.

    Supported factories:
      - make_budgeted_event_aer_calibrated / rifter_beaer_calibrated (default)
      - make_budgeted_event_aer / rifter_beaer

    Always enforces ``use_evidence_routing=True`` (no STMB path).
    """
    name = str(cfg.get("factory", "make_budgeted_event_aer_calibrated"))
    name = _FACTORY_ALIASES.get(name, name)
    channels = tuple(cfg.get("channels", [24, 48, 96, 192]))
    bottleneck_channels = cfg.get("bottleneck_channels", 384)
    dropout = cfg.get("dropout", 0.1)

    if name not in {
        "make_budgeted_event_aer",
        "make_budgeted_event_aer_calibrated",
    }:
        raise ValueError(
            f"Unsupported backbone factory '{name}'. "
            "Use make_budgeted_event_aer[_calibrated] or rifter_beaer[_calibrated] "
            "(RIFTER evidence routing). Legacy STMB factories were removed."
        )

    use_calib = name == "make_budgeted_event_aer_calibrated"

    kwargs = dict(
        channels=channels,
        bottleneck_channels=bottleneck_channels,
        dropout=dropout,
        use_bridges=True,
        bridge_mode="plain",
        refiner_mode="plain",
        fusion_mode=str(cfg.get("fusion_mode", "conflict_guided") or "conflict_guided"),
        conflict_cue_channels=cfg.get("conflict_cue_channels", 8),
        conflict_cue_weight=cfg.get("conflict_cue_weight", 1.0),
        conflict_local_kernel=cfg.get("conflict_local_kernel", 5),
        use_fit_conv=cfg.get("use_fit_conv", True),
        use_dynamic_sample=False,
        fit_conv_points=cfg.get("fit_conv_points", 5),
        use_directional_fit_conv=cfg.get("use_directional_fit_conv", True),
        detail_conv_type=cfg.get("detail_conv_type", "rgb_detail_fit_conv"),
        stable_conv_type=cfg.get("stable_conv_type", "ir_thermal_fit_conv"),
        use_evidence_routing=True,  # locked
        use_event_trigger=cfg.get("use_event_trigger", True),
        evidence_routing_levels=cfg.get("evidence_routing_levels", [4, 3, 2]),
        trigger_threshold=cfg.get("trigger_threshold", 0.20),
        trigger_hard_inference=cfg.get("trigger_hard_inference", True),
        trigger_block_size=cfg.get("trigger_block_size", 1),
        use_residual_calibration=cfg.get("use_residual_calibration", use_calib),
        residual_calibration_insert=cfg.get("residual_calibration_insert", ["aer"] if use_calib else []),
        residual_calibration_iters=cfg.get("residual_calibration_iters", 4),
        residual_calibration_identity_bias=cfg.get("residual_calibration_identity_bias", 1.5),
        residual_calibration_eps=cfg.get("residual_calibration_eps", 1e-6),
        use_crack_layer_refine=cfg.get("use_crack_layer_refine", True),
        crack_layer_refine_mode=cfg.get("crack_layer_refine_mode", "semantic_gap"),
        use_reparam=cfg.get("use_reparam", True),
        deploy_reparam=cfg.get("deploy_reparam", False),
        # Explicitly disabled (removed from RAID-Net)
        use_fourier_boundary_stmb=False,
        use_adaptive_bottleneck=False,
        use_stitch_bottleneck_guided_fusion=False,
        use_refine_head=False,
        use_token_mixer=False,
        use_cmo_bridge=False,
        use_seam_suppression=cfg.get("use_seam_suppression", False),
    )
    return AERModel(**kwargs)


__all__ = [
    "build_model",
    "make_budgeted_event_aer",
    "make_budgeted_event_aer_calibrated",
    "RIFTER_BEAER_CALIBRATED",
]
