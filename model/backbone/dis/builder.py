"""Build the dual-stream trunk for RAID-Net.

The implementation in :mod:`model.backbone.dis.dis` is the dual-stream model
implementation. This module only translates the existing RAID-Net YAML
vocabulary to the native constructor arguments:

``DLSC -> FiTConv2d``, ``SRA -> AER``, and ``HDR -> CGLR``.

This option is intentionally not part of the runtime model anymore.
"""

from __future__ import annotations 

from typing import Any ,Mapping 

from model .backbone .dis .dis import (
AERModel ,
DualInspectionStream ,
build_backbone ,
make_budgeted_event_aer ,
make_budgeted_event_aer_calibrated ,
make_dis ,
make_dis_calibrated ,
make_dual_unet_baseline ,
)
from model .backbone .unet import make_unet 

DIS_CALIBRATED ="dis_calibrated"

_FACTORY_ALIASES ={
"dis_calibrated":"dis_calibrated",
"build_backbone":"dis_calibrated",
"make_dis_calibrated":"dis_calibrated",
"dis":"dis",
"make_dis":"dis",
"make_dual_unet_baseline":"dis",
"unet":"unet",
"make_unet":"unet",
"dual_modal_unet":"unet",
}

# The actual keyword arguments accepted by AERModel. Keeping an explicit
# allow-list prevents old names from leaking into the active model.
_NATIVE_KEYS =(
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
"use_dynamic_sample",
"fit_conv_points",
"dysample_groups",
"use_directional_fit_conv",
"use_consistency_guided_fit_conv",
"cg_fit_levels",
"cg_agreement_channels",
"cg_agreement_local_kernel",
"cg_private_strengths",
"cg_shared_strengths",
"use_gate_descriptor",
"gate_descriptor_channels",
"gate_descriptor_freq_size",
"use_reparam",
"deploy_reparam",
"detail_conv_type",
"stable_conv_type",
"use_seam_suppression",
"use_cmo_bridge",
"cmo_max_offset",
"use_fourier_boundary_stmb",
"fourier_boundary_freq_size",
"use_evidence_routing",
"use_event_trigger",
"trigger_threshold",
"trigger_hard_inference",
"trigger_block_size",
"evidence_routing_levels",
"use_progressive_reliability_aer",
"pr_aer_levels",
"pr_aer_agreement_channels",
"pr_aer_agreement_local_kernel",
"pr_aer_stable_to_detail_cap",
"pr_aer_reliability_bias",
"pr_aer_suppress_reliability_discount",
"use_bag_boundary_prior_aer",
"bag_boundary_prior_levels",
"bag_boundary_hidden_channels",
"bag_detail_gain",
"bag_stable_to_detail_discount",
"bag_suppress_discount",
"bag_trigger_gain",
"bag_scale_init",
"force_no_suppress",
"sra_direction_mode",
"use_residual_calibration",
"residual_calibration_insert",
"residual_calibration_iters",
"residual_calibration_identity_bias",
"residual_calibration_eps",
"use_mgu_aer",
"mgu_levels",
"mgu_ratio",
"mgu_min_channels",
"mgu_kernel_size",
"mgu_residual_init",
"mgu_scale_cap",
"mgu_gate_init",
"mgu_norm",
"mgu_rms_guard",
"mgu_rms_min",
"mgu_rms_max",
"use_prior_fit_conv",
"prior_levels",
"detail_prior_weight",
"stable_prior_weight",
"prior_cell_size",
"prior_hidden_channels",
"prior_offset_gate",
"use_topo_evidence",
"topo_evidence_levels",
"topo_evidence_weight",
"topo_trigger_weight",
"topo_suppress_weight",
"use_topo_fit_conv",
"topo_fit_levels",
"topo_fit_weight",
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
"use_token_mixer",
"token_mixer_insert",
"token_mixer_grid",
"token_mixer_heads",
"token_mixer_mlp_ratio",
"token_mixer_residual_init",
"use_refine_head",
"refine_mid_dim",
"refine_residual_main_head",
"refine_scale_init",
"use_adaptive_bottleneck",
"adaptive_bottleneck_reduction",
"adaptive_bottleneck_use_channel_gate",
"adaptive_bottleneck_use_spatial_gate",
"adaptive_bottleneck_use_directional",
"use_contour_prior_bottleneck",
"contour_prior_hidden_channels",
"contour_prior_scale_init",
"use_stitch_bottleneck_guided_fusion",
"stitch_bottleneck_guided_fusion_reduction",
)


def _as_list (value :Any )->list [Any ]|None :
    if value is None :
        return None 
    if isinstance (value ,(list ,tuple ,set )):
        return list (value )
    return [value ]


def _active (value :Any )->bool :
    if isinstance (value ,str ):
        return value .strip ().lower ()not in {"","none","null","off","false","0"}
    return bool (value )


def _reject_retired_modules (cfg :Mapping [str ,Any ])->None :
    context =cfg .get ("context_module")
    if _active (context ):
        raise ValueError (
        "context_module/MSIC is not part of the native implementation. "
        "Remove it from the active configuration."
        )
    if _active (cfg .get ("use_msic")):
        raise ValueError ("use_msic is not supported by the native implementation.")


def _normalise_factory (cfg :Mapping [str ,Any ])->str :
    raw =str (cfg .get ("factory","dis_calibrated")or "dis_calibrated").strip ().lower ()
    return _FACTORY_ALIASES .get (raw ,raw )


def _normalise_insert (value :Any )->list [str ]:
    values =_as_list (value )or []
    if not values :
        return []
    aliases ={
    "aer":"aer",
    "acma":"aer",
    "sra":"aer",
    "era":"aer",
    "router":"aer",
    "evidence":"aer",
    }
    result =[]
    for item in values :
        token =str (item ).strip ().lower ()
        if token not in aliases :
            raise ValueError (
            "Unsupported residual_calibration_insert=%r. "
            "Use aer/acma/sra/era/router."%(item ,)
            )
        native =aliases [token ]
        if native not in result :
            result .append (native )
    return result 


def _set_alias_if_missing (
cfg :Mapping [str ,Any ],
kwargs :dict [str ,Any ],
native_key :str ,
aliases :tuple [str ,...],
)->None :
    if native_key in cfg :
        return 
    for key in aliases :
        if key in cfg :
            kwargs [native_key ]=cfg [key ]
            return 


def _factory_defaults (factory :str )->dict [str ,Any ]:
    common ={
    "channels":(24 ,48 ,96 ,192 ),
    "bottleneck_channels":384 ,
    "dropout":0.1 ,
    "bridge_mode":"plain",
    "refiner_mode":"plain",
    "conflict_cue_channels":8 ,
    "conflict_cue_weight":1.0 ,
    "conflict_local_kernel":5 ,
    "use_dynamic_sample":False ,
    "fit_conv_points":5 ,
    "dysample_groups":4 ,
    "use_directional_fit_conv":False ,
    "use_reparam":False ,
    "deploy_reparam":False ,
    "trigger_threshold":0.15 ,
    "trigger_hard_inference":False ,
    "trigger_block_size":1 ,
    "evidence_routing_levels":[4 ,3 ,2 ],
    "residual_calibration_insert":[],
    "residual_calibration_iters":4 ,
    "residual_calibration_identity_bias":1.5 ,
    "residual_calibration_eps":1.0e-6 ,
    "crack_layer_refine_levels":[3 ],
    "crack_layer_refine_mode":"semantic_gap",
    "crack_layer_refine_mid_ratio":0.5 ,
    "crack_layer_refine_scale_init":-3.0 ,
    "crack_layer_refine_gate_bias":-1.0 ,
    "crack_layer_refine_gap_weight":0.6 ,
    "crack_layer_refine_semantic_detach":True ,
    "crack_layer_refine_straight_suppress_weight":0.35 ,
    "crack_layer_refine_max_scale":0.25 ,
    }

    # A0: the dual-stream baseline.
    if factory in {"dis","make_dual_unet_baseline"}:
        return {
        **common ,
        "use_bridges":False ,
        "fusion_mode":"late",
        "use_fit_conv":False ,
        "use_evidence_routing":False ,
        "use_event_trigger":False ,
        "use_residual_calibration":False ,
        "use_crack_layer_refine":False ,
        }

        # A1: the native dual-stream route without the final HDR/CGLR block.
    if factory =="make_budgeted_event_aer":
        return {
        **common ,
        "use_bridges":True ,
        "fusion_mode":"conflict_guided",
        "use_fit_conv":True ,
        "use_directional_fit_conv":True ,
        "detail_conv_type":"rgb_detail_fit_conv",
        "stable_conv_type":"ir_thermal_fit_conv",
        "use_evidence_routing":True ,
        "use_event_trigger":True ,
        "trigger_threshold":0.20 ,
        "trigger_hard_inference":True ,
        "trigger_block_size":1 ,
        "evidence_routing_levels":[4 ,3 ,2 ],
        "use_residual_calibration":False ,
        "use_crack_layer_refine":False ,
        "use_reparam":True ,
        }

    if factory =="make_budgeted_event_aer_calibrated":
        return {
        **_factory_defaults ("make_budgeted_event_aer"),
        "use_residual_calibration":True ,
        "residual_calibration_insert":["aer"],
        }

        # Public RAID-Net final factory: the full model defaults.
    if factory =="dis_calibrated":
        return {
        **common ,
        "use_bridges":True ,
        "fusion_mode":"conflict_guided",
        "use_fit_conv":True ,
        "use_directional_fit_conv":True ,
        "detail_conv_type":"rgb_detail_fit_conv",
        "stable_conv_type":"ir_thermal_fit_conv",
        "use_evidence_routing":True ,
        "use_event_trigger":True ,
        "trigger_threshold":0.15 ,
        "trigger_hard_inference":False ,
        "evidence_routing_levels":[4 ,3 ,2 ],
        "use_residual_calibration":True ,
        "residual_calibration_insert":["aer"],
        "use_crack_layer_refine":True ,
        "use_reparam":True ,
        }

    raise ValueError (
    "Unsupported backbone factory %r. Use dis_calibrated, dis, "
    "make_budgeted_event_aer[_calibrated], or unet."%factory 
    )


def _native_kwargs (cfg :Mapping [str ,Any ],factory :str )->dict [str ,Any ]:
    _reject_retired_modules (cfg )
    kwargs =_factory_defaults (factory )

    # Native names always have precedence over compatibility aliases.
    for key in _NATIVE_KEYS :
        if key in cfg :
            kwargs [key ]=cfg [key ]

    _set_alias_if_missing (cfg ,kwargs ,"use_fit_conv",("use_dlsc",))
    if "use_fit_conv"not in cfg and "use_dlsc"not in cfg :
        mode =str (cfg .get ("refine_mode","")or "").strip ().lower ()
        if mode :
            if mode not in {"none","plain","off","dlsc","fit","fitconv"}:
                raise ValueError ("Unsupported refine_mode=%r."%cfg ["refine_mode"])
            kwargs ["use_fit_conv"]=mode in {"dlsc","fit","fitconv"}

    _set_alias_if_missing (
    cfg ,
    kwargs ,
    "use_directional_fit_conv",
    ("use_directional_dlsc","use_directional_seamweave"),
    )
    _set_alias_if_missing (cfg ,kwargs ,"fit_conv_points",("dlsc_points","seam_points"))
    _set_alias_if_missing (cfg ,kwargs ,"fit_conv_learn_offsets",("dlsc_learn_offsets",))
    _set_alias_if_missing (cfg ,kwargs ,"fit_conv_direction_mixing",("dlsc_direction_mixing",))

    if "detail_conv_type"not in cfg and "detail_branch_type"in cfg :
        detail_type =str (cfg ["detail_branch_type"]).strip ().lower ()
        kwargs ["detail_conv_type"]=(
        "rgb_detail_fit_conv"
        if detail_type in {"rgb_detail_stream","rgb_detail_fit_conv","dlsc"}
        else cfg ["detail_branch_type"]
        )
    if "stable_conv_type"not in cfg and "stable_branch_type"in cfg :
        stable_type =str (cfg ["stable_branch_type"]).strip ().lower ()
        kwargs ["stable_conv_type"]=(
        "ir_thermal_fit_conv"
        if stable_type in {"ir_thermal_stream","ir_thermal_fit_conv","dlsc"}
        else cfg ["stable_branch_type"]
        )

    if any (key in cfg for key in ("use_evidence_routing","use_sra","use_era")):
        kwargs ["use_evidence_routing"]=bool (
        cfg .get ("use_evidence_routing",cfg .get ("use_sra",cfg .get ("use_era",False )))
        )

        # Specialized stream blocks instantiate DLSC internally; the module switch
        # must also replace these blocks when sampling is disabled.
    if not kwargs ["use_fit_conv"]:
        kwargs ["use_directional_fit_conv"]=False 
        for key in ("detail_conv_type","stable_conv_type"):
            if kwargs .get (key )in {"rgb_detail_fit_conv","ir_thermal_fit_conv","fit_conv","directional_fit_conv"}:
                kwargs [key ]="plain"

    if any (key in cfg for key in ("use_crack_layer_refine","use_hdr","use_defect_layer_refine")):
        kwargs ["use_crack_layer_refine"]=bool (
        cfg .get (
        "use_crack_layer_refine",
        cfg .get ("use_hdr",cfg .get ("use_defect_layer_refine",False )),
        )
        )

    _set_alias_if_missing (
    cfg ,
    kwargs ,
    "crack_layer_refine_levels",
    ("hdr_levels","defect_refine_levels"),
    )
    _set_alias_if_missing (
    cfg ,
    kwargs ,
    "crack_layer_refine_mode",
    ("hdr_mode","defect_layer_refine_mode"),
    )
    _set_alias_if_missing (
    cfg ,
    kwargs ,
    "crack_layer_refine_mid_ratio",
    ("hdr_mid_ratio","defect_layer_refine_mid_ratio"),
    )
    _set_alias_if_missing (
    cfg ,
    kwargs ,
    "crack_layer_refine_scale_init",
    ("hdr_scale_init","defect_layer_refine_scale_init"),
    )
    _set_alias_if_missing (
    cfg ,
    kwargs ,
    "crack_layer_refine_gate_bias",
    ("hdr_gate_bias","defect_layer_refine_gate_bias"),
    )
    _set_alias_if_missing (
    cfg ,
    kwargs ,
    "crack_layer_refine_detail_weight",
    ("hdr_detail_weight","defect_layer_refine_detail_weight"),
    )
    _set_alias_if_missing (
    cfg ,
    kwargs ,
    "crack_layer_refine_stable_weight",
    ("hdr_stable_weight","defect_layer_refine_stable_weight"),
    )
    _set_alias_if_missing (
    cfg ,
    kwargs ,
    "crack_layer_refine_gap_weight",
    ("hdr_gap_weight","defect_layer_refine_gap_weight"),
    )
    _set_alias_if_missing (
    cfg ,
    kwargs ,
    "crack_layer_refine_semantic_detach",
    ("hdr_semantic_detach","defect_layer_refine_semantic_detach"),
    )
    _set_alias_if_missing (
    cfg ,
    kwargs ,
    "crack_layer_refine_straight_suppress_weight",
    ("hdr_straight_suppress_weight","defect_layer_refine_straight_suppress_weight"),
    )
    _set_alias_if_missing (
    cfg ,
    kwargs ,
    "crack_layer_refine_max_scale",
    ("hdr_max_scale","defect_layer_refine_max_scale"),
    )
    _set_alias_if_missing (
    cfg ,
    kwargs ,
    "crack_layer_refine_l2_stable_weight",
    ("hdr_l2_stable_weight","defect_layer_refine_l2_stable_weight"),
    )

    if "residual_calibration_insert"not in cfg :
        for key in ("sra_calibration_insert","era_calibration_insert","acma_calibration_insert"):
            if key in cfg :
                kwargs ["residual_calibration_insert"]=cfg [key ]
                break 
    kwargs ["residual_calibration_insert"]=_normalise_insert (
    kwargs .get ("residual_calibration_insert")
    )

    # Legacy ablation files explicitly disable SRA. In that case the native
    # The A0 path must not silently retain the final model's bridges.
    if "use_bridges"not in cfg and any (
    key in cfg for key in ("use_evidence_routing","use_sra","use_era")
    ):
        kwargs ["use_bridges"]=bool (kwargs ["use_evidence_routing"])

    if kwargs ["use_evidence_routing"]and not kwargs ["use_bridges"]:
        raise ValueError ("SRA/evidence routing requires use_bridges=true.")

        # A route-less baseline uses late fusion. Keep an explicit
        # fusion_mode override if an old diagnostic file intentionally requests it.
    if (
    not kwargs ["use_evidence_routing"]
    and "fusion_mode"not in cfg 
    and factory =="dis_calibrated"
    ):
        kwargs ["fusion_mode"]="late"

    kwargs ["channels"]=tuple (int (x )for x in kwargs ["channels"])
    for key in (
    "evidence_routing_levels",
    "cg_fit_levels",
    "pr_aer_levels",
    "bag_boundary_prior_levels",
    "mgu_levels",
    "prior_levels",
    "topo_evidence_levels",
    "topo_fit_levels",
    "crack_layer_refine_levels",
    ):
        if key in kwargs and kwargs [key ]is not None and isinstance (kwargs [key ],int ):
            kwargs [key ]=[kwargs [key ]]

    return kwargs 


def build_model (cfg :Mapping [str ,Any ]|None )->Any :
    """Construct a dual-stream trunk from a ``backbone``/``model`` block."""
    cfg =dict (cfg or {})
    factory =_normalise_factory (cfg )
    if factory =="unet":
        return make_unet (cfg )
    if factory not in {
    "dis",
    "dis_calibrated",
    "make_budgeted_event_aer",
    "make_budgeted_event_aer_calibrated",
    }:
        raise ValueError (
        "Unsupported backbone factory %r. Use dis_calibrated, dis, "
        "make_budgeted_event_aer[_calibrated], or unet."%factory 
        )
    return DualInspectionStream (**_native_kwargs (cfg ,factory ))


__all__ =[
"DIS_CALIBRATED",
"build_model",
"build_backbone",
"make_dis",
"make_dis_calibrated",
"make_unet",
"make_budgeted_event_aer",
"make_budgeted_event_aer_calibrated",
"make_dual_unet_baseline",
"AERModel",
]
