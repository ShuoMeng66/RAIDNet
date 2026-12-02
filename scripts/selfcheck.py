#!/usr/bin/env python3
"""Fast structural checks for the model implementation.

These checks intentionally avoid training, optimization, GPU benchmarking, and
dataset access. They validate the interfaces that the Linux training command
will use after the repository is synchronized.
"""

from __future__ import annotations 

import importlib .util 
import sys 
from pathlib import Path 

import torch 
import yaml 

_REPO =Path (__file__ ).resolve ().parents [1 ]
sys .path .insert (0 ,str (_REPO ))


def _load_yaml (relative_path :str )->dict :
    with (_REPO /relative_path ).open ("r",encoding ="utf-8")as handle :
        return yaml .safe_load (handle )or {}


def _forward (model :torch .nn .Module ,size :int =32 ):
    model .eval ()
    with torch .no_grad ():
        logits ,aux =model (
        torch .randn (1 ,6 ,size ,size ),
        return_aux =True ,
        )
    assert logits .shape ==(1 ,1 ,size ,size ),tuple (logits .shape )
    assert isinstance (aux ,dict )
    return logits ,aux 


def test_public_aliases ():
    from model .backbone .dis .dis import (
    AERBlock ,
    AERModel ,
    CrackLayerRefineBlock ,
    DLSC ,
    DLSCConv2d ,
    DualInspectionStream ,
    FiTConv2d ,
    HDR ,
    SRA ,
    SensorReliabilityArbiter ,
    )

    assert DualInspectionStream is AERModel 
    assert DLSC is FiTConv2d is DLSCConv2d 
    assert SRA is AERBlock is SensorReliabilityArbiter 
    assert HDR is CrackLayerRefineBlock 
    print ("OK public aliases: DIS/DLSC/SRA/HDR -> native model")


def test_final_config ():
    from model .model import build_raidnet 

    cfg =_load_yaml ("config/main/A4_full.yaml")
    model =build_raidnet (cfg ,device =torch .device ("cpu"))
    assert not hasattr (model ,"legacy_frontend")
    assert not hasattr (model ,"frontend")
    assert model .backbone .use_fit_conv is True 
    assert model .backbone .use_evidence_routing is True 
    assert model .backbone .use_crack_layer_refine is True 
    assert model .backbone .crack_layer_refine_levels =={2 ,3 }
    logits ,aux =_forward (model )
    fusion_stats =aux ["backbone_aux"].get ("fusion_stats")
    assert isinstance (fusion_stats ,list )
    assert all (isinstance (item ,dict )for item in fusion_stats )
    print ("OK final config:",tuple (logits .shape ),"fusion_levels=",len (fusion_stats ))


def test_a0_and_unet_entries ():
    from model .model import build_raidnet 

    a0 ={
    "backbone":{
    "factory":"make_dual_unet_baseline",
    },
    "raid":{"num_classes":1 },
    }
    a0_model =build_raidnet (a0 ,device =torch .device ("cpu"))
    assert a0_model .backbone .use_fit_conv is False 
    assert a0_model .backbone .use_evidence_routing is False 
    assert a0_model .backbone .use_crack_layer_refine is False 
    _forward (a0_model )

    unet ={
    "backbone":{
    "factory":"unet",
    "base_channels":8 ,
    },
    "raid":{"num_classes":1 },
    }
    unet_model =build_raidnet (unet ,device =torch .device ("cpu"))
    logits ,_ =_forward (unet_model )
    print ("OK A0 and UNet compatibility entries:",tuple (logits .shape ))


def test_legacy_public_names ():
    from model .model import build_raidnet 

    cfg =_load_yaml ("config/hdr/H3_l3.yaml")
    model =build_raidnet (cfg ,device =torch .device ("cpu"))
    assert model .backbone .use_fit_conv is True 
    assert model .backbone .use_evidence_routing is True 
    assert model .backbone .use_crack_layer_refine is True 
    _forward (model )
    print ("OK legacy DLSC/SRA/HDR aliases")


def test_removed_frontend_rejected ():
    from model .model import build_raidnet 

    bad ={
    "backbone":{"factory":"dis_calibrated"},
    "raid":{"legacy":True ,"num_classes":1 },
    }
    try :
        build_raidnet (bad ,device =torch .device ("cpu"))
    except ValueError as exc :
        assert "removed"in str (exc ).lower ()
    else :
        raise AssertionError ("an enabled retired frontend should be rejected")
    print ("OK retired frontend rejected")


def test_checkpoint_layouts ():
    from model .model import build_raidnet ,load_raid_state_dict 

    cfg =_load_yaml ("config/main/A4_full.yaml")
    source =build_raidnet (cfg ,device =torch .device ("cpu"))
    state =source .state_dict ()

    layouts ={
    "wrapped":state ,
    "ddp_wrapped":{f"module.{key }":value for key ,value in state .items ()},
    "native":{
    key [len ("backbone."):]if key .startswith ("backbone.")else key :value 
    for key ,value in state .items ()
    },
    "native_ddp":{
    f"module.{key [len ('backbone.'):]if key .startswith ('backbone.')else key }":value 
    for key ,value in state .items ()
    },
    }
    for name ,layout in layouts .items ():
        target =build_raidnet (cfg ,device =torch .device ("cpu"))
        missing ,unexpected =load_raid_state_dict (target ,layout ,strict =True )
        assert not missing and not unexpected ,(name ,missing ,unexpected )
    print ("OK checkpoint layouts:",", ".join (layouts ))


def test_native_factory_parity ():
    from model .backbone .dis .builder import _native_kwargs 
    from model .backbone .dis .dis import make_dis_calibrated 

    native =make_dis_calibrated ()
    translated =type (native )(**_native_kwargs ({},"dis_calibrated"))
    native_state =native .state_dict ()
    translated_state =translated .state_dict ()
    assert list (native_state )==list (translated_state )
    for key in native_state :
        assert native_state [key ].shape ==translated_state [key ].shape ,key 
    print ("OK native factory parity:",len (native_state ),"state entries")


def test_removed_files ():
    for relative_path in (
    "model/raid/frontend.py",
    "model/raid/legacy_frontend.py",
    "model/module/legacy_frontend.py",
    ):
        assert not (_REPO /relative_path ).exists (),relative_path 
    assert importlib .util .find_spec ("model.raid.legacy_frontend")is None 
    print ("OK retired modules absent")


def main ():
    test_public_aliases ()
    test_final_config ()
    test_a0_and_unet_entries ()
    test_legacy_public_names ()
    test_removed_frontend_rejected ()
    test_checkpoint_layouts ()
    test_native_factory_parity ()
    test_removed_files ()
    print ("ALL SELF-CHECKS PASSED")


if __name__ =="__main__":
    main ()
