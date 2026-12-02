#!/usr/bin/env python3
"""Re-evaluate saved ablation checkpoints with the fixed val metrics.

Usage:
  python scripts/reeval_checkpoints.py --data data/config/crack900.yaml --device 0
  python scripts/reeval_checkpoints.py --data data/config/crack900.yaml --device 0 --runs A0_base A4_full
"""

from __future__ import annotations 

import argparse 
import csv 
import json 
import sys 
from pathlib import Path 
from typing import Any ,Dict ,List ,Optional 

import torch 
from torch .utils .data import DataLoader 

_REPO =Path (__file__ ).resolve ().parents [1 ]
if str (_REPO )not in sys .path :
    sys .path .insert (0 ,str (_REPO ))

from dataset .dataloader import build_dataset 
from model .model import build_raidnet 
from train import load_cfg ,merge_configs ,normalize_data_cfg ,_resolve_path 
from utils .eval_loop import evaluate_loader 
from utils .metrics import enrich_binary_metrics 

DEFAULT_RUNS =[
f"{ident }/seed_{seed }"
for ident in ("A0","A1","A2","A3","A4","D0","D1","D2","S0","S1")
for seed in (42 ,2024 ,3407 )
]
DEFAULT_RUNS +=["H2/seed_42","H3/seed_42"]


def _device_from_arg (s :Optional [str ])->torch .device :
    if s is None :
        return torch .device ("cuda:0"if torch .cuda .is_available ()else "cpu")
    d =str (s ).strip ()
    if d .isdigit ():
        return torch .device (f"cuda:{d }")
    return torch .device (d )


def _load_ckpt_cfg (ckpt :dict ,fallback_cfg :dict )->dict :
    cfg =ckpt .get ("cfg")or fallback_cfg 
    if not isinstance (cfg ,dict ):
        return fallback_cfg 
        # Ensure dataset root from current --data wins if missing/stale
    if "dataset"in fallback_cfg :
        cfg ={**cfg ,"dataset":{**(cfg .get ("dataset")or {}),**fallback_cfg ["dataset"]}}
    return cfg 


def reeval_one (
ckpt_path :Path ,
fallback_cfg :dict ,
device :torch .device ,
threshold :float ,
max_batches :int ,
)->Dict [str ,Any ]:
    ckpt =torch .load (ckpt_path ,map_location =device ,weights_only =False )
    cfg =_load_ckpt_cfg (ckpt if isinstance (ckpt ,dict )else {},fallback_cfg )
    if "dataset"not in cfg or "root"not in cfg .get ("dataset",{}):
        raise RuntimeError (f"{ckpt_path }: missing dataset.root in ckpt cfg / --data")
    cfg ["dataset"]["root"]=str (_resolve_path (Path (cfg ["dataset"]["root"])))

    model =build_raidnet (cfg ,device =device )
    state =ckpt ["model"]if isinstance (ckpt ,dict )and "model"in ckpt else ckpt 
    from model .model import load_raid_state_dict 

    load_raid_state_dict (model ,state ,strict =True )
    model .eval ()

    num_classes =int (cfg .get ("raid",{}).get ("num_classes")or cfg .get ("dataset",{}).get ("num_classes")or 1 )
    ignore_index =int (cfg .get ("train",{}).get ("ignore_index",255 ))
    thr =float (cfg .get ("eval",{}).get ("threshold",cfg .get ("train",{}).get ("threshold",threshold )))
    selection =str (cfg .get ("eval",{}).get ("selection_metric","mdice")).strip ().lower ()

    val_ds =build_dataset (cfg ,split ="val")
    bs =int (cfg ["dataset"].get ("batch_size",4 ))
    nw =int (cfg ["dataset"].get ("num_workers",0 ))
    loader =DataLoader (
    val_ds ,
    batch_size =bs ,
    shuffle =False ,
    num_workers =nw ,
    pin_memory =device .type =="cuda",
    )
    metrics =evaluate_loader (
    model ,
    loader ,
    device ,
    num_classes =num_classes ,
    threshold =thr ,
    ignore_index =ignore_index ,
    max_batches =max_batches ,
    selection_metric =selection ,
    )
    if num_classes <=1 :
        metrics =enrich_binary_metrics (metrics )
    meta ={
    "ckpt":str (ckpt_path ),
    "epoch":ckpt .get ("epoch")if isinstance (ckpt ,dict )else None ,
    "step":ckpt .get ("step")if isinstance (ckpt ,dict )else None ,
    "logged_metrics":ckpt .get ("metrics")if isinstance (ckpt ,dict )else {},
    "legacy_option":bool (cfg .get ("raid",{}).get ("legacy",False )),
    "industrial_curriculum":bool (cfg .get ("train",{}).get ("industrial_curriculum",False )),
    "threshold":thr ,
    "selection_metric":selection ,
    }
    return {**meta ,**metrics }


def main ()->int :
    p =argparse .ArgumentParser (description ="Re-evaluate RAID-Net ablation checkpoints")
    p .add_argument ("--data",type =Path ,required =True ,help ="Dataset yaml")
    p .add_argument ("--experiments",type =Path ,default =_REPO /"experiments/ablation/rebuild_20261018")
    p .add_argument ("--runs",nargs ="+",default =DEFAULT_RUNS )
    p .add_argument ("--ckpts",nargs ="+",default =["best.pt","last.pt"])
    p .add_argument ("--device",type =str ,default =None )
    p .add_argument ("--threshold",type =float ,default =0.40 )
    p .add_argument ("--max-batches",type =int ,default =0 )
    p .add_argument (
    "--config-fallback",
    type =Path ,
    default =None ,
    help ="Optional method yaml if ckpt lacks cfg (default: config/<run>.yaml)",
    )
    args =p .parse_args ()

    device =_device_from_arg (args .device )
    if device .type =="cuda":
        torch .cuda .set_device (device )
    print (f"[reeval] device={device }")

    data_raw =load_cfg (args .data if args .data .is_absolute ()else _REPO /args .data )
    data_n =normalize_data_cfg (data_raw )

    exp_root =args .experiments if args .experiments .is_absolute ()else _REPO /args .experiments 
    rows :List [Dict [str ,Any ]]=[]

    for run in args .runs :
        run_dir =exp_root /run 
        if not run_dir .is_dir ():
            print (f"[reeval] SKIP missing run dir: {run_dir }")
            continue 
        fb_cfg_path =args .config_fallback 
        if fb_cfg_path is None :
            cand =_REPO /"config"/f"{run }.yaml"
            fb_cfg_path =cand if cand .is_file ()else None 
        fallback =merge_configs (load_cfg (fb_cfg_path )if fb_cfg_path else {},data_n )

        for name in args .ckpts :
            ckpt_path =run_dir /name 
            if not ckpt_path .is_file ():
                print (f"[reeval] SKIP missing {ckpt_path }")
                continue 
            print (f"[reeval] {run }/{name } ...",flush =True )
            try :
                m =reeval_one (ckpt_path ,fallback ,device ,args .threshold ,args .max_batches )
            except Exception as exc :
                print (f"[reeval] FAIL {ckpt_path }: {exc }")
                continue 
            row ={"run":run ,"ckpt_name":name ,**m }
            rows .append (row )
            out_json =run_dir /f"metrics_{Path (name ).stem }.json"
            with out_json .open ("w",encoding ="utf-8")as f :
                json .dump (row ,f ,indent =2 )
            score =row .get ("val_score")
            f1 =row .get ("val_f1")
            iou =row .get ("val_iou",row .get ("val_miou"))
            mdice =row .get ("val_mdice")
            miou =row .get ("val_miou_mean",row .get ("val_miou"))
            print (
            f"  score={score :.4f} f1={f1 if f1 is None else f'{f1 :.4f}'} "
            f"iou={iou if iou is None else f'{iou :.4f}'} "
            f"mdice={mdice if mdice is None else f'{mdice :.4f}'} "
            f"miou_mean={miou if miou is None else f'{miou :.4f}'} "
            f"epoch={row .get ('epoch')} step={row .get ('step')}",
            flush =True ,
            )

            # Per-run pick better of best.pt vs last.pt by val_score
    by_run :Dict [str ,List [Dict [str ,Any ]]]={}
    for r in rows :
        by_run .setdefault (r ["run"],[]).append (r )

    summary_rows =[]
    for run ,items in by_run .items ():
        best_item =max (items ,key =lambda x :float (x .get ("val_score")or -1.0 ))
        summary_rows .append (
        {
        "run":run ,
        "selected_ckpt":best_item ["ckpt_name"],
        "val_score":best_item .get ("val_score"),
        "val_f1":best_item .get ("val_f1"),
        "val_iou":best_item .get ("val_iou"),
        "val_mdice":best_item .get ("val_mdice"),
        "val_miou_mean":best_item .get ("val_miou_mean",best_item .get ("val_miou")),
        "val_dice_bg":best_item .get ("val_dice_bg"),
        "val_iou_bg":best_item .get ("val_iou_bg"),
        "val_precision":best_item .get ("val_precision"),
        "val_recall":best_item .get ("val_recall"),
        "val_miss_rate":best_item .get ("val_miss_rate"),
        "val_far":best_item .get ("val_far"),
        "legacy_option":best_item .get ("legacy_option"),
        "industrial_curriculum":best_item .get ("industrial_curriculum"),
        "epoch":best_item .get ("epoch"),
        "step":best_item .get ("step"),
        "note":"fg F1 is selection metric; mDice/mIoU_mean are mmseg-style means",
        }
        )
        # Promote selected weights to best_reeval.pt for clarity (copy path ref in json only)
        sel_src =exp_root /run /best_item ["ckpt_name"]
        sel_dst =exp_root /run /"best_reeval.pt"
        if sel_src .is_file ():
            torch .save (torch .load (sel_src ,map_location ="cpu",weights_only =False ),sel_dst )
            print (f"[reeval] {run }: selected {best_item ['ckpt_name']} → {sel_dst .name }")

    exp_root .mkdir (parents =True ,exist_ok =True )
    summary_path =exp_root /"ablation_summary.csv"
    fields =[
    "run",
    "selected_ckpt",
    "val_score",
    "val_f1",
    "val_iou",
    "val_mdice",
    "val_miou_mean",
    "val_dice_bg",
    "val_iou_bg",
    "val_precision",
    "val_recall",
    "val_miss_rate",
    "val_far",
    "legacy_option",
    "industrial_curriculum",
    "epoch",
    "step",
    "note",
    ]
    with summary_path .open ("w",newline ="",encoding ="utf-8")as f :
        w =csv .DictWriter (f ,fieldnames =fields ,extrasaction ="ignore")
        w .writeheader ()
        for r in summary_rows :
            w .writerow (r )

    detail_path =exp_root /"ablation_reeval_detail.csv"
    if rows :
        detail_fields =list (rows [0 ].keys ())
        with detail_path .open ("w",newline ="",encoding ="utf-8")as f :
            w =csv .DictWriter (f ,fieldnames =detail_fields ,extrasaction ="ignore")
            w .writeheader ()
            for r in rows :
                w .writerow (r )

    print (f"[reeval] wrote {summary_path }")
    print (f"[reeval] wrote {detail_path }")
    print ("\n=== Ablation summary (reeval) ===")
    for r in summary_rows :
        print (
        f"  {r ['run']:28s}  ckpt={r ['selected_ckpt']:8s}  "
        f"F1={r .get ('val_f1')}  IoU={r .get ('val_iou')}  "
        f"mDice={r .get ('val_mdice')}  mIoU={r .get ('val_miou_mean')}  "
        f"score={r .get ('val_score')}"
        )
    return 0 if summary_rows else 1 


if __name__ =="__main__":
    raise SystemExit (main ())
