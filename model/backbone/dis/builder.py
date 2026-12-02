"""Configuration-to-constructor builder for the RAIDNet dual-stream trunk."""

from __future__ import annotations

from typing import Any, Mapping

from model.backbone.dis.dis import (
    AERModel,
    DualInspectionStream,
    build_backbone,
    make_dis_calibrated,
)

DIS_CALIBRATED = "dis_calibrated"

_FACTORY_ALIASES = {
    "dis_calibrated": "dis_calibrated",
    "build_backbone": "dis_calibrated",
    "make_dis_calibrated": "dis_calibrated",
    "raidnet": "dis_calibrated",
}

_NATIVE_KEYS = (
    "channels",
    "bottleneck_channels",
    "dropout",
    "use_bridges",
    "bridge_mode",
    "refiner_mode",
    "fusion_mode",
    "conflict_cue_channels",
    "conflict_cue_weight",
    "conflict_local_kernel",
    "use_fit_conv",
    "fit_conv_learn_offsets",
    "fit_conv_direction_mixing",
    "fit_conv_points",
    "use_directional_fit_conv",
    "gate_descriptor_freq_size",
    "use_reparam",
    "deploy_reparam",
    "detail_conv_type",
    "stable_conv_type",
    "use_evidence_routing",
    "use_event_trigger",
    "trigger_threshold",
    "trigger_hard_inference",
    "trigger_block_size",
    "evidence_routing_levels",
    "force_no_suppress",
    "sra_direction_mode",
    "use_residual_calibration",
    "residual_calibration_insert",
    "residual_calibration_iters",
    "residual_calibration_identity_bias",
    "residual_calibration_eps",
    "use_crack_layer_refine",
    "crack_layer_refine_levels",
    "crack_layer_refine_mid_ratio",
    "crack_layer_refine_scale_init",
    "crack_layer_refine_gate_bias",
    "crack_layer_refine_detail_weight",
    "crack_layer_refine_stable_weight",
    "crack_layer_refine_mode",
    "crack_layer_refine_gap_weight",
    "crack_layer_refine_semantic_detach",
    "crack_layer_refine_straight_suppress_weight",
    "crack_layer_refine_max_scale",
    "crack_layer_refine_l2_stable_weight",
)


def _as_list(value: Any) -> list[Any] | None:
    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _normalise_factory(cfg: Mapping[str, Any]) -> str:
    raw = str(cfg.get("factory", "dis_calibrated") or "dis_calibrated").strip().lower()
    return _FACTORY_ALIASES.get(raw, raw)


def _normalise_insert(value: Any) -> list[str]:
    values = _as_list(value) or []
    if not values:
        return []
    aliases = {
        "aer": "aer",
        "sra": "aer",
        "router": "aer",
        "evidence": "aer",
    }
    result = []
    for item in values:
        token = str(item).strip().lower()
        if token not in aliases:
            raise ValueError(
                f"Unsupported residual_calibration_insert={item!r}. Use sra or aer."
            )
        native = aliases[token]
        if native not in result:
            result.append(native)
    return result


def _set_alias_if_missing(
    cfg: Mapping[str, Any],
    kwargs: dict[str, Any],
    native_key: str,
    aliases: tuple[str, ...],
) -> None:
    if native_key in cfg:
        return
    for key in aliases:
        if key in cfg:
            kwargs[native_key] = cfg[key]
            return


def _factory_defaults(factory: str) -> dict[str, Any]:
    if factory != "dis_calibrated":
        raise ValueError(
            f"Unsupported backbone factory {factory!r}. Use 'dis_calibrated'."
        )
    return {
        "channels": (24, 48, 96, 192),
        "bottleneck_channels": 384,
        "dropout": 0.1,
        "use_bridges": True,
        "bridge_mode": "plain",
        "refiner_mode": "plain",
        "fusion_mode": "conflict_guided",
        "conflict_cue_channels": 8,
        "conflict_cue_weight": 1.0,
        "conflict_local_kernel": 5,
        "use_fit_conv": True,
        "fit_conv_points": 5,
        "use_directional_fit_conv": True,
        "detail_conv_type": "rgb_detail_fit_conv",
        "stable_conv_type": "ir_thermal_fit_conv",
        "use_evidence_routing": True,
        "use_event_trigger": True,
        "trigger_threshold": 0.15,
        "trigger_hard_inference": False,
        "trigger_block_size": 1,
        "evidence_routing_levels": [4, 3, 2],
        "use_residual_calibration": True,
        "residual_calibration_insert": ["aer"],
        "residual_calibration_iters": 4,
        "residual_calibration_identity_bias": 1.5,
        "residual_calibration_eps": 1.0e-6,
        "use_crack_layer_refine": True,
        "crack_layer_refine_levels": [3, 2],
        "crack_layer_refine_mode": "semantic_gap",
        "crack_layer_refine_mid_ratio": 0.5,
        "crack_layer_refine_scale_init": -3.0,
        "crack_layer_refine_gate_bias": -1.0,
        "crack_layer_refine_gap_weight": 0.6,
        "crack_layer_refine_semantic_detach": True,
        "crack_layer_refine_straight_suppress_weight": 0.35,
        "crack_layer_refine_max_scale": 0.25,
        "use_reparam": True,
        "deploy_reparam": False,
        "fit_conv_learn_offsets": True,
        "fit_conv_direction_mixing": True,
        "sra_direction_mode": "adaptive",
        "force_no_suppress": False,
    }


def _native_kwargs(cfg: Mapping[str, Any], factory: str) -> dict[str, Any]:
    kwargs = _factory_defaults(factory)

    for key in _NATIVE_KEYS:
        if key in cfg:
            kwargs[key] = cfg[key]

    _set_alias_if_missing(cfg, kwargs, "use_fit_conv", ("use_dlsc",))
    _set_alias_if_missing(
        cfg, kwargs, "use_directional_fit_conv", ("use_directional_dlsc",)
    )
    _set_alias_if_missing(cfg, kwargs, "fit_conv_points", ("dlsc_points",))
    _set_alias_if_missing(
        cfg, kwargs, "fit_conv_learn_offsets", ("dlsc_learn_offsets",)
    )
    _set_alias_if_missing(
        cfg, kwargs, "fit_conv_direction_mixing", ("dlsc_direction_mixing",)
    )

    if "detail_conv_type" not in cfg and "detail_branch_type" in cfg:
        detail_type = str(cfg["detail_branch_type"]).strip().lower()
        kwargs["detail_conv_type"] = (
            "rgb_detail_fit_conv"
            if detail_type in {"rgb_detail_stream", "rgb_detail_fit_conv", "dlsc"}
            else cfg["detail_branch_type"]
        )
    if "stable_conv_type" not in cfg and "stable_branch_type" in cfg:
        stable_type = str(cfg["stable_branch_type"]).strip().lower()
        kwargs["stable_conv_type"] = (
            "ir_thermal_fit_conv"
            if stable_type in {"ir_thermal_stream", "ir_thermal_fit_conv", "dlsc"}
            else cfg["stable_branch_type"]
        )

    if any(key in cfg for key in ("use_evidence_routing", "use_sra")):
        kwargs["use_evidence_routing"] = bool(
            cfg.get("use_evidence_routing", cfg.get("use_sra", False))
        )

    if not kwargs["use_fit_conv"]:
        kwargs["use_directional_fit_conv"] = False
        for key in ("detail_conv_type", "stable_conv_type"):
            if kwargs.get(key) in {
                "rgb_detail_fit_conv",
                "ir_thermal_fit_conv",
                "fit_conv",
                "directional_fit_conv",
            }:
                kwargs[key] = "plain"

    if any(key in cfg for key in ("use_crack_layer_refine", "use_hdr")):
        kwargs["use_crack_layer_refine"] = bool(
            cfg.get("use_crack_layer_refine", cfg.get("use_hdr", False))
        )

    _set_alias_if_missing(cfg, kwargs, "crack_layer_refine_levels", ("hdr_levels",))
    _set_alias_if_missing(cfg, kwargs, "crack_layer_refine_mode", ("hdr_mode",))
    _set_alias_if_missing(
        cfg, kwargs, "crack_layer_refine_mid_ratio", ("hdr_mid_ratio",)
    )
    _set_alias_if_missing(
        cfg, kwargs, "crack_layer_refine_scale_init", ("hdr_scale_init",)
    )
    _set_alias_if_missing(
        cfg, kwargs, "crack_layer_refine_gate_bias", ("hdr_gate_bias",)
    )
    _set_alias_if_missing(
        cfg, kwargs, "crack_layer_refine_detail_weight", ("hdr_detail_weight",)
    )
    _set_alias_if_missing(
        cfg, kwargs, "crack_layer_refine_stable_weight", ("hdr_stable_weight",)
    )
    _set_alias_if_missing(
        cfg, kwargs, "crack_layer_refine_gap_weight", ("hdr_gap_weight",)
    )
    _set_alias_if_missing(
        cfg, kwargs, "crack_layer_refine_semantic_detach", ("hdr_semantic_detach",)
    )
    _set_alias_if_missing(
        cfg,
        kwargs,
        "crack_layer_refine_straight_suppress_weight",
        ("hdr_straight_suppress_weight",),
    )
    _set_alias_if_missing(
        cfg, kwargs, "crack_layer_refine_max_scale", ("hdr_max_scale",)
    )
    _set_alias_if_missing(
        cfg, kwargs, "crack_layer_refine_l2_stable_weight", ("hdr_l2_stable_weight",)
    )

    if "residual_calibration_insert" not in cfg and "sra_calibration_insert" in cfg:
        kwargs["residual_calibration_insert"] = cfg["sra_calibration_insert"]
    kwargs["residual_calibration_insert"] = _normalise_insert(
        kwargs.get("residual_calibration_insert")
    )

    if kwargs["use_evidence_routing"] and not kwargs["use_bridges"]:
        raise ValueError("SRA routing requires use_bridges=true.")

    kwargs["channels"] = tuple(int(x) for x in kwargs["channels"])
    for key in ("evidence_routing_levels", "crack_layer_refine_levels"):
        if (
            key in kwargs
            and kwargs[key] is not None
            and isinstance(kwargs[key], int)
        ):
            kwargs[key] = [kwargs[key]]

    return kwargs


def build_model(cfg: Mapping[str, Any] | None) -> DualInspectionStream:
    """Construct the RAIDNet dual-stream trunk from a ``backbone`` config block."""
    cfg = dict(cfg or {})
    factory = _normalise_factory(cfg)
    return DualInspectionStream(**_native_kwargs(cfg, factory))


__all__ = [
    "DIS_CALIBRATED",
    "build_model",
    "build_backbone",
    "make_dis_calibrated",
    "AERModel",
]
