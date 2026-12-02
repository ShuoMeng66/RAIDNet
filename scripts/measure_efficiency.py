#!/usr/bin/env python3
"""Measure params / GFLOPs / latency for ablation configs (no training).

Examples:
  python scripts/measure_efficiency.py --device 0
  python scripts/measure_efficiency.py --configs config/main/A0_base.yaml config/main/A4_full.yaml --device 0
"""

from __future__ import annotations 

import argparse 
import csv 
import sys 
from pathlib import Path 

import torch 
import yaml 

_REPO =Path (__file__ ).resolve ().parents [1 ]
sys .path .insert (0 ,str (_REPO ))

from model .model import build_raidnet 
from utils .efficiency import format_efficiency_line ,measure_efficiency ,save_efficiency_json 

DEFAULT_CONFIGS =[
"config/main/A0_base.yaml",
"config/A0-curriculum.yaml",
"config/main/A4_full.yaml",
"config/main/A4_full.yaml",
]


def main ()->int :
    p =argparse .ArgumentParser (description ="Measure RAID-Net efficiency")
    p .add_argument ("--configs",nargs ="+",default =DEFAULT_CONFIGS )
    p .add_argument ("--device",type =str ,default =None )
    p .add_argument ("--input-size",type =int ,default =256 )
    p .add_argument ("--batch-size",type =int ,default =1 )
    p .add_argument ("--warmup",type =int ,default =None )
    p .add_argument ("--iters",type =int ,default =None )
    p .add_argument ("--out",type =Path ,default =_REPO /"experiments"/"efficiency_summary.csv")
    args =p .parse_args ()

    if args .device is None :
        device =torch .device ("cuda:0"if torch .cuda .is_available ()else "cpu")
    else :
        d =str (args .device ).strip ()
        device =torch .device (f"cuda:{d }")if d .isdigit ()else torch .device (d )
    if device .type =="cuda":
        torch .cuda .set_device (device )

    warmup =args .warmup if args .warmup is not None else (10 if device .type =="cpu"else 20 )
    iters =args .iters if args .iters is not None else (20 if device .type =="cpu"else 50 )

    rows =[]
    for rel in args .configs :
        path =Path (rel )if Path (rel ).is_absolute ()else _REPO /rel 
        with path .open ("r",encoding ="utf-8")as f :
            cfg =yaml .safe_load (f )
        model =build_raidnet (cfg ,device =device )
        model .eval ()
        stats =measure_efficiency (
        model ,
        device =device ,
        input_size =args .input_size ,
        batch_size =args .batch_size ,
        warmup =warmup ,
        iters =iters ,
        measure_deploy =device .type =="cuda",
        )
        stats ["config"]=path .name 
        exp_id =(cfg .get ("experiment")or {}).get ("id",path .stem )
        stats ["experiment_id"]=exp_id 
        out_dir =_REPO /"experiments"/str (exp_id )
        save_efficiency_json (stats ,out_dir /"efficiency.json")
        print (f"[{path .name }] {format_efficiency_line (stats )}")
        rows .append (stats )

    args .out .parent .mkdir (parents =True ,exist_ok =True )
    fields =[
    "config",
    "experiment_id",
    "params_M",
    "gflops",
    "latency_ms",
    "latency_ms_median",
    "latency_deploy_ms_mean",
    "gflops_method",
    "device",
    ]
    with args .out .open ("w",newline ="",encoding ="utf-8")as f :
        w =csv .DictWriter (f ,fieldnames =fields ,extrasaction ="ignore")
        w .writeheader ()
        for r in rows :
            w .writerow (r )
    print (f"[efficiency] summary → {args .out }")
    return 0 


if __name__ =="__main__":
    raise SystemExit (main ())
