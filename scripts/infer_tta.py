#!/usr/bin/env python3
"""Example: run TTA inference on a checkpoint.

  python scripts/infer_tta.py --config config/main/A4_full.yaml --ckpt experiments/.../last.pt
"""

from __future__ import annotations 

import argparse 
import sys 
from pathlib import Path 

import torch 
import yaml 

_REPO =Path (__file__ ).resolve ().parents [1 ]
sys .path .insert (0 ,str (_REPO ))

from model .model import build_raidnet 
from utils .tta import predict_tta ,tta_from_dict 


def main ()->int :
    p =argparse .ArgumentParser ()
    p .add_argument ("--config",type =Path ,required =True )
    p .add_argument ("--ckpt",type =Path ,default =None )
    p .add_argument ("--size",type =int ,default =128 )
    args =p .parse_args ()

    cfg =yaml .safe_load (args .config .read_text (encoding ="utf-8"))or {}
    device =torch .device ("cuda"if torch .cuda .is_available ()else "cpu")
    model =build_raidnet (cfg ,device =device )
    if args .ckpt and args .ckpt .is_file ():
        state =torch .load (args .ckpt ,map_location =device )
        model .load_state_dict (state .get ("model",state ),strict =False )
    model .eval ()

    tta_cfg =tta_from_dict (cfg .get ("eval",{}).get ("tta",{"enable":True ,"hflip":True }))
    x =torch .randn (1 ,6 ,args .size ,args .size ,device =device )
    with torch .no_grad ():
        pred =predict_tta (model ,x ,tta_cfg )
    print (f"TTA pred shape={tuple (pred .shape )} avg={float (pred .mean ()):.4f} cfg={tta_cfg }")
    return 0 


if __name__ =="__main__":
    raise SystemExit (main ())
