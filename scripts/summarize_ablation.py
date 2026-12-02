#!/usr/bin/env python3
"""Export only completed runs from the fresh campaign; preserve comparisons."""
from __future__ import annotations 

import argparse 
import csv 
import hashlib 
import json 
import math 
from pathlib import Path 
import statistics 

import yaml 

ROOT =Path (__file__ ).resolve ().parents [1 ]
METRICS ={
"mDice_percent":"val_mdice","mIoU_percent":"val_miou",
"crack_IoU_percent":"val_iou_fg","crack_Dice_percent":"val_dice_fg",
"precision_percent":"val_precision_fg","recall_percent":"val_recall_fg",
"specificity_percent":"val_recall_bg",
}


def write_csv (path ,rows ):
    path .parent .mkdir (parents =True ,exist_ok =True )
    with path .open ("w",newline ="",encoding ="utf-8")as stream :
        writer =csv .DictWriter (stream ,fieldnames =list (rows [0 ]))
        writer .writeheader ()
        writer .writerows (rows )


def collect_run (plan ,run ,experiments ):
    directory =experiments /run ["id"]/f"seed_{run ['seed']}"
    row ={"id":run ["id"],"seed":run ["seed"],"phase":run ["phase"],
    "config":run ["config"],"status":"pending","selection_epoch":"",
    "checkpoint":str (directory /"best.pt"),"log":str (directory /"train_log.csv"),
    **{name :""for name in METRICS }}
    if not (directory /"run_manifest.json").is_file ():
        if (directory /"best.pt").exists ():
            raise ValueError (f"Unattributed checkpoint rejected: {directory }")
        return row 
    manifest =json .loads ((directory /"run_manifest.json").read_text (encoding ="utf-8"))
    expected =yaml .safe_load ((ROOT /run ["config"]).read_text (encoding ="utf-8"))
    assert manifest ["experiment"]["campaign"]==plan ["campaign"],directory 
    assert manifest ["experiment"]["id"]==run ["id"]and manifest ["seed"]==run ["seed"],directory 
    assert not manifest ["smoke"],"Smoke outputs cannot be reported as experiments"
    assert manifest ["initialization"]=="random"
    assert manifest ["config_sha256"]==hashlib .sha256 ((ROOT /run ["config"]).read_bytes ()).hexdigest (),directory 
    assert manifest ["data_sha256"]==hashlib .sha256 ((ROOT /plan ["dataset"]).read_bytes ()).hexdigest (),directory 
    if manifest .get ("status")!="completed":
        row ["status"]="incomplete"
        return row 
    assert manifest ["completed_epochs"]==expected ["train"]["epochs"],directory 
    import torch 
    checkpoint =torch .load (directory /"best.pt",map_location ="cpu",weights_only =True )
    cfg =checkpoint ["cfg"]
    assert cfg ["experiment"]["campaign"]==plan ["campaign"]and cfg ["experiment"]["id"]==run ["id"]
    assert cfg ["train"]["seed"]==run ["seed"]
    assert cfg ["backbone"]==expected ["backbone"]and cfg ["eval"]==expected ["eval"]
    assert cfg ["loss"]==expected ["loss"]
    for key in ("epochs","lr","weight_decay","augment","ohm","industrial_curriculum"):
        assert cfg ["train"][key ]==expected ["train"][key ],(directory ,key )
    metrics =checkpoint ["metrics"]
    assert metrics ["val_selection"]=="val_mdice"and float (metrics ["val_threshold"])==0.40 
    # Confirm checkpoint selection against this run's own validation history.
    with (directory /"train_log.csv").open (encoding ="utf-8",newline ="")as stream :
        history =[r for r in csv .DictReader (stream )if r .get ("val_mdice")not in {None ,""}]
    best =max (history ,key =lambda r :float (r ["val_mdice"]))
    assert int (best ["epoch"])==int (checkpoint ["epoch"]),directory 
    assert abs (float (best ["val_mdice"])-float (metrics ["val_mdice"]))<1e-6 ,directory 
    row .update ({"status":"completed","selection_epoch":int (checkpoint ["epoch"])+1 })
    for name ,key in METRICS .items ():
        value =float (metrics [key ])
        assert math .isfinite (value )
        row [name ]=value *100.0 
    return row 


def summarize (experiments =None ,tables =ROOT /"paper/table"):
    plan =yaml .safe_load ((ROOT /"config/plan.yaml").read_text (encoding ="utf-8"))
    experiments =Path (experiments or ROOT /"experiments/ablation"/plan ["campaign"])
    rows =[collect_run (plan ,run ,experiments )for run in plan ["runs"]]
    lookup ={(r ["id"],r ["seed"]):r for r in rows }
    config_lookup ={c ["id"]:yaml .safe_load ((ROOT /c ["config"]).read_text (encoding ="utf-8"))for c in plan ["configurations"]}
    filenames ={"main":"crack900_ablation.csv","dlsc":"dlsc_mechanism_ablation.csv",
    "sra":"sra_mechanism_ablation.csv","hdr":"hdr_position_ablation.csv"}
    for name ,spec in plan ["tables"].items ():
        seeds =spec ["seeds"]
        if name in {"dlsc","sra"}and not all (
        lookup [(ident ,seed )]["status"]=="completed"for ident in spec ["ids"]for seed in seeds 
        ):
            seeds =[42 ]
        output =[]
        for ident in spec ["ids"]:
            selected =[lookup [(ident ,seed )]for seed in seeds ]
            complete =all (r ["status"]=="completed"for r in selected )
            cfg =config_lookup [ident ]
            row ={"configuration":ident ,"description":cfg ["experiment"]["name"],
            "hdr_position":"+".join (f"L{x }"for x in sorted (cfg ["backbone"]["hdr_levels"]))or "None",
            "seeds":";".join (map (str ,seeds )),"n":len (seeds )if complete else 0 ,
            "statistic":"mean_and_sample_std"if len (seeds )>1 else "single_common_seed",
            "status":"completed"if complete else "pending"}
            for metric in METRICS :
                values =[r [metric ]for r in selected ]if complete else []
                row [metric ]=f"{statistics .mean (values ):.6f}"if values else ""
                row [metric .replace ("_percent","_std_percent")]=f"{statistics .stdev (values ):.6f}"if len (values )>1 else ""
            output .append (row )
        write_csv (Path (tables )/filenames [name ],output )
    write_csv (Path (tables )/"ablation_runs.csv",rows )
    completed =sum (r ["status"]=="completed"for r in rows )
    print (f"Fresh ablation campaign: {completed }/32 completed; comparison tables unchanged.")


if __name__ =="__main__":
    parser =argparse .ArgumentParser (description =__doc__ )
    parser .add_argument ("--experiments",type =Path )
    parser .add_argument ("--tables",type =Path ,default =ROOT /"paper/table")
    args =parser .parse_args ()
    summarize (args .experiments ,args .tables )
