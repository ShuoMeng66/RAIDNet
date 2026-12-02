"""RAID-Net dual-stream crack segmentation model.

The wrapper keeps the training and checkpoint interfaces used by RAID-Net.
The network implements the DIS/DLSC/SRA/HDR design described in the paper.
"""

from __future__ import annotations 

from collections .abc import Mapping 
from typing import Any ,Optional 

import torch 
import torch .nn as nn 

from model .backbone .dis .builder import build_model 
from model .backbone .dis .dis import (
AERBlock ,
AERModel ,
CrackLayerRefineBlock ,
FiTConv2d ,
)


def _extract_state_dict (state :Mapping [str ,Any ])->dict [str ,Any ]:
    """Extract a model state from common checkpoint containers."""
    current :Any =state 
    for key in ("model","state_dict","model_state_dict","weights"):
        if isinstance (current ,Mapping )and key in current and isinstance (current [key ],Mapping ):
            current =current [key ]
            break 
    if not isinstance (current ,Mapping ):
        raise TypeError ("Checkpoint does not contain a model state dictionary.")
    if not current :
        raise ValueError ("Checkpoint model state dictionary is empty.")
    return {str (k ):v for k ,v in current .items ()}


def strip_module_prefix (state :Mapping [str ,Any ])->dict [str ,Any ]:
    """Remove uniform DDP/model prefixes without touching mixed key sets."""
    result ={str (k ):v for k ,v in state .items ()}
    changed =True 
    while changed and result :
        changed =False 
        for prefix in ("module.",):
            if all (key .startswith (prefix )for key in result ):
                result ={key [len (prefix ):]:value for key ,value in result .items ()}
                changed =True 
    return result 


def _candidate_states (state :Mapping [str ,Any ])->list [dict [str ,Any ]]:
    base =strip_module_prefix (_extract_state_dict (state ))
    candidates =[base ]

    if all (key .startswith ("model.")for key in base ):
        candidates .append ({key [6 :]:value for key ,value in base .items ()})
    if all (key .startswith ("backbone.")for key in base ):
        candidates .append ({key [9 :]:value for key ,value in base .items ()})
    else :
        candidates .append ({f"backbone.{key }":value for key ,value in base .items ()})

        # Some older DDP saves contain module.backbone.* after one prefix pass.
    if all (key .startswith ("model.backbone.")for key in base ):
        candidates .append ({key [6 :]:value for key ,value in base .items ()})

    unique =[]
    seen =set ()
    for candidate in candidates :
        signature =tuple (sorted (candidate ))
        if signature not in seen :
            seen .add (signature )
            unique .append (candidate )
    return unique 


def _state_match_score (candidate :Mapping [str ,Any ],target :Mapping [str ,Any ])->tuple [int ,int ]:
    exact =0 
    names =0 
    for key ,value in candidate .items ():
        if key not in target :
            continue 
        names +=1 
        target_value =target [key ]
        if hasattr (value ,"shape")and tuple (value .shape )==tuple (target_value .shape ):
            exact +=1 
    return exact ,names 


def load_raid_state_dict (
model :nn .Module ,
state :Mapping [str ,Any ],
strict :bool =True ,
):
    """Load native or RAIDNet-wrapped checkpoints.

    Accepted key layouts include:
    ``native_key``, ``backbone.native_key``, ``module.native_key`` and
    ``module.backbone.native_key``. No extra parameters are optional anymore.
    """
    target =model .state_dict ()
    candidates =_candidate_states (state )
    candidate =max (candidates ,key =lambda item :_state_match_score (item ,target ))
    score =_state_match_score (candidate ,target )
    if score [0 ]==0 :
        raise RuntimeError (
        "No checkpoint parameters match the current model. "
        "The checkpoint may belong to a different architecture."
        )

    try :
        missing ,unexpected =model .load_state_dict (candidate ,strict =False )
    except RuntimeError as exc :
        raise RuntimeError (f"Checkpoint shape mismatch: {exc }")from exc 

    missing =list (missing )
    unexpected =list (unexpected )
    if strict and (missing or unexpected ):
        raise RuntimeError (
        "state_dict mismatch missing=%s unexpected=%s"%(missing ,unexpected )
        )
    return missing ,unexpected 


class RAIDNet (nn .Module ):
    """Compatibility wrapper: ``(B,6,H,W) -> (B,1,H,W)``."""

    def __init__ (self ,backbone :nn .Module ,num_classes :Optional [int ]=None ):
        super ().__init__ ()
        self .backbone =backbone 
        self .num_classes =int (num_classes )if num_classes is not None else 1 
        if self .num_classes !=1 :
            raise ValueError (
            "The native implementation is a binary crack-segmentation model; "
            f"received num_classes={self .num_classes }."
            )

    @staticmethod 
    def _unpack (output :Any )->tuple [torch .Tensor ,Any ]:
        if isinstance (output ,Mapping ):
            logits =output .get ("logits",output .get ("pred"))
            if logits is None :
                raise RuntimeError ("Backbone auxiliary output has no logits/pred entry.")
            return logits ,dict (output )
        if isinstance (output ,(tuple ,list )):
            if not output :
                raise RuntimeError ("Backbone returned an empty tuple/list.")
            return output [0 ],output [1 ]if len (output )>1 else {}
        return output ,{}

    def forward (self ,x :torch .Tensor ,return_aux :bool =False ):
        output =self .backbone (x ,return_aux =return_aux )
        logits ,aux =self ._unpack (output )
        if return_aux :
            if not isinstance (aux ,Mapping ):
                aux ={"backbone_output":aux }
            return logits ,{"backbone_aux":dict (aux )}
        return logits 

    def switch_to_deploy (self ):
        if hasattr (self .backbone ,"switch_to_deploy"):
            self .backbone .switch_to_deploy ()
        return self 



def build_raidnet (cfg :Mapping [str ,Any ],device :Optional [torch .device ]=None )->RAIDNet :
    """Build RAID-Net using the dual-stream trunk and no frontend."""
    cfg =dict (cfg or {})
    if "legacy_frontend" in cfg:
        raise ValueError ("Config key 'legacy_frontend' was removed; use the model/backbone block.")

    raid_cfg =cfg .get ("raid")or {}
    if not isinstance (raid_cfg ,Mapping ):
        raise TypeError ("Config key 'raid' must be a mapping when provided.")

    if isinstance (cfg .get ("backbone"),Mapping ):
        backbone_cfg =dict (cfg ["backbone"])
    elif isinstance (cfg .get ("model"),Mapping ):
        backbone_cfg =dict (cfg ["model"])
    else :
        backbone_cfg =dict (cfg )

    backbone =build_model (backbone_cfg )
    num_classes =raid_cfg .get ("num_classes")
    if num_classes is None :
        dataset_cfg =cfg .get ("dataset")or {}
        num_classes =dataset_cfg .get ("num_classes",cfg .get ("nc",1 ))
    model =RAIDNet (backbone =backbone ,num_classes =int (num_classes or 1 ))
    if device is not None :
        model =model .to (device )
    return model 


__all__ =[
"RAIDNet",
"build_raidnet",
"load_raid_state_dict",
"strip_module_prefix",
# Compatibility exports used by older analysis scripts. These are native
# These classes, not a second implementation.
"AERModel",
"AERBlock",
"FiTConv2d",
"CrackLayerRefineBlock",
]
