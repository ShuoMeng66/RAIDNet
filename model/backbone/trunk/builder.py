"""Build DualStreamTrunk for RAID-Net (TIE industrial RGB–IR segmentation)."""

from __future__ import annotations

from model.backbone.trunk.trunk import (
    DualStreamTrunk,
    make_dual_stream_trunk,
    make_dual_stream_trunk_calibrated,
)

DUAL_STREAM_TRUNK_CALIBRATED = "dual_stream_trunk_calibrated"
_FACTORY_ALIASES = {
    "dual_stream_trunk_calibrated": "make_dual_stream_trunk_calibrated",
    "dual_stream_trunk": "make_dual_stream_trunk",
    "build_backbone": "make_dual_stream_trunk_calibrated",
}


def build_model(cfg: dict):
    """Construct trunk from yaml ``backbone:`` block."""
    name = str(cfg.get("factory", "dual_stream_trunk_calibrated"))
    name = _FACTORY_ALIASES.get(name, name)
    channels = tuple(cfg.get("channels", [24, 48, 96, 192]))
    bottleneck_channels = cfg.get("bottleneck_channels", 384)
    dropout = cfg.get("dropout", 0.1)

    if name not in {
        "make_dual_stream_trunk",
        "make_dual_stream_trunk_calibrated",
    }:
        raise ValueError(
            f"Unsupported backbone factory '{name}'. "
            "Use dual_stream_trunk[_calibrated] / make_dual_stream_trunk[_calibrated]."
        )

    use_calib = name == "make_dual_stream_trunk_calibrated"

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
        use_tkm=cfg.get("use_tkm", True),
        use_dynamic_sample=False,
        tkm_points=cfg.get("tkm_points", 5),
        tkm_mode=cfg.get("tkm_mode", "knot"),
        use_directional_tkm=cfg.get("use_directional_tkm", True),
        detail_branch_type=cfg.get("detail_branch_type", "rgb_detail_tkm"),
        stable_branch_type=cfg.get("stable_branch_type", "ir_thermal_tkm"),
        use_evidence_routing=True,
        use_event_trigger=cfg.get("use_event_trigger", True),
        evidence_routing_levels=cfg.get("evidence_routing_levels", [4, 3, 2]),
        trigger_threshold=cfg.get("trigger_threshold", 0.20),
        trigger_hard_inference=cfg.get("trigger_hard_inference", True),
        trigger_block_size=cfg.get("trigger_block_size", 1),
        use_residual_calibration=cfg.get("use_residual_calibration", use_calib),
        residual_calibration_insert=cfg.get(
            "residual_calibration_insert", ["router"] if use_calib else []
        ),
        residual_calibration_iters=cfg.get("residual_calibration_iters", 4),
        residual_calibration_identity_bias=cfg.get("residual_calibration_identity_bias", 1.5),
        residual_calibration_eps=cfg.get("residual_calibration_eps", 1e-6),
        use_defect_layer_refine=cfg.get("use_defect_layer_refine", True),
        defect_layer_refine_mode=cfg.get("defect_layer_refine_mode", "semantic_gap"),
        use_reparam=cfg.get("use_reparam", True),
        deploy_reparam=cfg.get("deploy_reparam", False),
        use_fourier_boundary_stmb=False,
        use_adaptive_bottleneck=False,
        use_stitch_bottleneck_guided_fusion=False,
        use_refine_head=False,
        use_token_mixer=False,
        use_cmo_bridge=False,
        use_seam_suppression=cfg.get("use_seam_suppression", False),
    )
    return DualStreamTrunk(**kwargs)


__all__ = [
    "build_model",
    "make_dual_stream_trunk",
    "make_dual_stream_trunk_calibrated",
    "DUAL_STREAM_TRUNK_CALIBRATED",
]
