"""Train RAID-Net (single-GPU or torchrun DDP).

Examples:
  python train.py --config config/main/A4_full.yaml --data data/config/crack900.yaml --smoke
  python train.py --config config/main/A4_full.yaml --data data/config/crack900.yaml --device 0

4-GPU DDP:
  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29501 \\
    train.py --config config/main/A4_full.yaml --data data/config/crack900.yaml
"""

from __future__ import annotations 

import argparse 
import copy 
import csv 
import hashlib 
import json 
import os 
import random 
import sys 
import time 
from pathlib import Path 
from typing import Any ,Dict ,Optional 

import numpy as np 
import torch 
import torch .distributed as dist 
import yaml 
from torch .nn .parallel import DistributedDataParallel as DDP 
from torch .utils .data import DataLoader ,DistributedSampler 

_REPO =Path (__file__ ).resolve ().parent 
if str (_REPO )not in sys .path :
    sys .path .insert (0 ,str (_REPO ))

from dataset .dataloader import build_dataset 
from model .model import build_raidnet 
from utils .augment import BatchAugmentor 
from utils .acma_loss import extract_fusion_stats ,fusion_budget_loss 
from utils .efficiency import format_efficiency_line ,measure_efficiency ,save_efficiency_json 
from utils .eval_loop import better_score ,evaluate_loader 
from utils .noise import IndustrialNoiseSimulator 
from utils .ohm import OHMLoss ,ohm_from_dict 
from utils .tta import tta_from_dict 

_CSV_FIELDS =(
"epoch",
"step",
"loss",
"lr",
"time_sec",
"val_score",
"val_mdice",
"val_miou",
"val_mfscore",
"val_aacc",
"val_f1",
"val_iou",
"is_best",
"params_M",
"gflops",
"latency_ms",
)


class CsvLogger :
    """Append-only training log → ``train_log.csv`` under the run output dir."""

    def __init__ (self ,path :Path ):
        self .path =Path (path )
        self .path .parent .mkdir (parents =True ,exist_ok =True )
        self ._t0 =time .perf_counter ()
        write_header =not self .path .is_file ()or self .path .stat ().st_size ==0 
        self ._fp =self .path .open ("a",newline ="",encoding ="utf-8")
        self ._writer =csv .DictWriter (self ._fp ,fieldnames =_CSV_FIELDS ,extrasaction ="ignore")
        if write_header :
            self ._writer .writeheader ()
            self ._fp .flush ()

    def log (self ,*,epoch :int ,step :int ,loss :float ,lr :float ,**extra )->None :
        row ={
        "epoch":int (epoch ),
        "step":int (step ),
        "loss":f"{float (loss ):.6f}",
        "lr":f"{float (lr ):.8e}",
        "time_sec":f"{time .perf_counter ()-self ._t0 :.3f}",
        "val_score":"",
        "val_mdice":"",
        "val_miou":"",
        "val_mfscore":"",
        "val_aacc":"",
        "val_f1":"",
        "val_iou":"",
        "is_best":"",
        "params_M":"",
        "gflops":"",
        "latency_ms":"",
        }
        for k ,v in extra .items ():
            if k in row and v is not None and v !="":
                row [k ]=v if isinstance (v ,str )else (f"{float (v ):.6f}"if isinstance (v ,float )else v )
        self ._writer .writerow (row )
        self ._fp .flush ()

    def close (self )->None :
        self ._fp .close ()


def resolve_output_dir (train_cfg :dict ,default :str ="experiments/raidnet")->Path :
    out =Path (train_cfg .get ("output_dir",default ))
    if not out .is_absolute ():
        out =(_REPO /out ).resolve ()
    if train_cfg .get ("fresh_start")and is_main_process (is_dist_launched (),dist_rank ()):
        if out .exists ()and any (out .iterdir ()):
            raise FileExistsError (f"Fresh training requires an empty output directory: {out }")
    out .mkdir (parents =True ,exist_ok =True )
    return out 


def load_cfg (path :Path )->dict :
    with path .open ("r",encoding ="utf-8")as f :
        return yaml .safe_load (f )or {}


def deep_merge (base :Dict [str ,Any ],overlay :Dict [str ,Any ])->Dict [str ,Any ]:
    out =copy .deepcopy (base )if base else {}
    for k ,v in (overlay or {}).items ():
        if isinstance (v ,dict )and isinstance (out .get (k ),dict ):
            out [k ]=deep_merge (out [k ],v )
        else :
            out [k ]=copy .deepcopy (v )
    return out 


def _resolve_path (p :Path )->Path :
    if p .is_absolute ():
        return p 
    return (_REPO /p ).resolve ()


def normalize_data_cfg (raw :dict )->dict :
    if not raw :
        return {}
    if "dataset"in raw and isinstance (raw ["dataset"],dict )and "path"not in raw and "root"not in raw :
        ds =dict (raw ["dataset"])
        if "path"in ds and "root"not in ds :
            ds ["root"]=ds ["path"]
        return {**{k :v for k ,v in raw .items ()if k !="dataset"},"dataset":ds }

    if "path"in raw or ("nc"in raw and "root"not in (raw .get ("dataset")or {})):
        path =raw .get ("path")or (raw .get ("dataset")or {}).get ("root")
        name =raw .get ("name")or Path (str (path or "dataset")).name 
        task =str (raw .get ("task","binary")).lower ()
        nc =int (raw .get ("nc",1 if task =="binary"else 1 ))
        names =raw .get ("names")or (["crack"]if nc ==1 else [str (i )for i in range (nc )])
        ds ={
        "name":name ,
        "root":path ,
        "split_train":raw .get ("train","train"),
        "split_val":raw .get ("val",raw .get ("test","val")),
        "image_size":int (raw .get ("imgsz",raw .get ("image_size",512 ))),
        "batch_size":int (raw .get ("batch",raw .get ("batch_size",4 ))),
        "num_workers":int (raw .get ("workers",raw .get ("num_workers",0 ))),
        "num_classes":nc ,
        "names":names ,
        "task":task ,
        }
        if isinstance (raw .get ("dataset"),dict ):
            ds =deep_merge (ds ,raw ["dataset"])
            if "path"in ds and "root"not in ds :
                ds ["root"]=ds .pop ("path")
        out ={
        k :v 
        for k ,v in raw .items ()
        if k 
        not in {
        "path",
        "train",
        "val",
        "test",
        "nc",
        "names",
        "imgsz",
        "batch",
        "workers",
        "task",
        "name",
        "dataset",
        "image_size",
        "batch_size",
        "num_workers",
        "num_classes",
        }
        }
        out ["dataset"]=ds 
        return out 

    if "dataset"in raw :
        ds =dict (raw ["dataset"])
        if "path"in ds and "root"not in ds :
            ds ["root"]=ds ["path"]
        return {**raw ,"dataset":ds }
    return raw 


def merge_configs (ablation :dict ,data :dict |None )->dict :
    data_n =normalize_data_cfg (data or {})
    cfg =deep_merge (data_n ,ablation or {})
    ds =cfg .setdefault ("dataset",{})
    if "legacy_frontend" in cfg:
        raise ValueError ("Config key 'legacy_frontend' was removed; use 'raid:' for frontend options.")
    raid =cfg .setdefault ("raid",{})
    if "num_classes"in ds and "num_classes"not in raid :
        raid ["num_classes"]=ds ["num_classes"]
    elif "num_classes"in raid and "num_classes"not in ds :
        ds ["num_classes"]=raid ["num_classes"]
    train =cfg .setdefault ("train",{})
    train .setdefault ("ddp",False )
    return cfg 


def dist_world_size ()->int :
    return int (os .environ .get ("WORLD_SIZE","1"))


def dist_rank ()->int :
    return int (os .environ .get ("RANK","0"))


def dist_local_rank ()->int :
    return int (os .environ .get ("LOCAL_RANK","0"))


def is_dist_launched ()->bool :
    return dist_world_size ()>1 


def unwrap_model (model ):
    return model .module if isinstance (model ,DDP )else model 


def is_main_process (ddp :bool ,rank :int )->bool :
    return (not ddp )or rank ==0 


def set_seed (seed :int )->None :
    random .seed (seed )
    np .random .seed (seed )
    torch .manual_seed (seed )
    if torch .cuda .is_available ():
        torch .cuda .manual_seed_all (seed )


def save_ckpt (
path :Path ,
model ,
cfg ,
opt ,
epoch :int ,
step :int ,
metrics :Optional [dict ]=None ,
efficiency :Optional [dict ]=None ,
)->None :
    torch .save (
    {
    "model":unwrap_model (model ).state_dict (),
    "optimizer":opt .state_dict (),
    "cfg":cfg ,
    "epoch":epoch ,
    "step":step ,
    "metrics":metrics or {},
    "efficiency":efficiency or {},
    },
    path ,
    )


def _resolve_efficiency_input_size (cfg :dict ,train_cfg :dict )->int |list :
    eff =train_cfg .get ("efficiency",{})
    if isinstance (eff ,dict )and eff .get ("input_size")is not None :
        return eff ["input_size"]
    ds =cfg .get ("dataset",{})
    for key in ("image_size","img_size","input_size","size"):
        if key in ds :
            return ds [key ]
    return 256 


def main ():
    p =argparse .ArgumentParser (description ="Train RAID-Net")
    p .add_argument ("--config",type =Path ,required =True ,help ="Method yaml under config/")
    p .add_argument ("--data",type =Path ,default =None ,help ="Dataset yaml under data/config/")
    p .add_argument ("--smoke",action ="store_true",help ="Synthetic smoke train")
    p .add_argument ("--max-steps",type =int ,default =0 )
    p .add_argument ("--epochs",type =int ,default =None ,help ="Override train.epochs in yaml")
    p .add_argument ("--seed",type =int ,default =None ,help ="Random seed for this fresh run")
    p .add_argument ("--output-dir",type =Path ,default =None ,help ="Isolated output directory for this run")
    p .add_argument (
    "--device",
    type =str ,
    default =None ,
    help ="Device id or name: 0 / cuda:0 / cpu (ignored under torchrun)",
    )
    p .add_argument ("--local-rank","--local_rank",type =int ,default =None ,dest ="local_rank")
    args =p .parse_args ()

    ablation =load_cfg (args .config )
    data_cfg =load_cfg (args .data )if args .data else {}
    cfg =merge_configs (ablation ,data_cfg )

    if args .epochs is not None :
        cfg .setdefault ("train",{})["epochs"]=int (args .epochs )
    if args .seed is not None :
        cfg .setdefault ("train",{})["seed"]=args .seed 
        previous =Path (cfg ["train"].get ("output_dir","experiments/ablation/run/seed_42"))
        if previous .name .startswith ("seed_"):
            cfg ["train"]["output_dir"]=str (previous .parent /f"seed_{args .seed }")
    if args .output_dir is not None :
        cfg .setdefault ("train",{})["output_dir"]=str (args .output_dir )
    elif args .smoke :
        cfg .setdefault ("train",{})["output_dir"]=str (
        Path ("experiments/ablation/_smoke")/args .config .stem /f"seed_{cfg ['train'].get ('seed',42 )}"
        )
    if args .smoke :
        cfg .setdefault ("train",{})["efficiency"]={"enable":False }

    ddp =is_dist_launched ()
    rank =dist_rank ()
    local_rank =args .local_rank if args .local_rank is not None else dist_local_rank ()
    world =dist_world_size ()
    is_main =is_main_process (ddp ,rank )
    train_cfg =cfg .get ("train",{})
    if bool (train_cfg .get ("ddp"))and not ddp and is_main :
        print ("[train] yaml train.ddp=true but WORLD_SIZE=1; launch with torchrun --nproc_per_node=4")

    seed =int (train_cfg .get ("seed",42 ))
    set_seed (seed +rank )

    if ddp :
        if not torch .cuda .is_available ():
            raise SystemExit ("DDP (torchrun) requires CUDA")
        torch .cuda .set_device (local_rank )
        device =torch .device (f"cuda:{local_rank }")
        dist .init_process_group (backend ="nccl")
        if args .device is not None and is_main :
            print (f"[train] ignore --device={args .device } under torchrun; using local_rank={local_rank }")
    elif args .device is None :
        device =torch .device ("cuda:0"if torch .cuda .is_available ()else "cpu")
    else :
        d =str (args .device ).strip ()
        device =torch .device (f"cuda:{d }"if d .isdigit ()else d )
    if device .type =="cuda":
        if not torch .cuda .is_available ():
            raise SystemExit (f"CUDA requested ({device }) but torch.cuda.is_available() is False")
        if not ddp :
            torch .cuda .set_device (device )
    if is_main :
        extra =f" ({torch .cuda .get_device_name (device )})"if device .type =="cuda"else ""
        ddp_msg =f" ddp={ddp } world={world } rank={rank }"if ddp else ""
        print (f"[train] device={device }{extra }{ddp_msg }")

    if "dataset"in cfg and "num_classes"in cfg ["dataset"]:
        nc =int (cfg ["dataset"]["num_classes"])
        cfg .setdefault ("raid",{})["num_classes"]=nc 

    model =build_raidnet (cfg ,device =device )
    model .train ()
    if ddp :
        model =DDP (
        model ,
        device_ids =[local_rank ],
        output_device =local_rank ,
        find_unused_parameters =True ,
        )
    eval_cfg =cfg .get ("eval",{})
    opt =torch .optim .Adam (
    model .parameters (),
    lr =float (train_cfg .get ("lr",1e-4 )),
    weight_decay =float (train_cfg .get ("weight_decay",0.0 )),
    )
    sim =IndustrialNoiseSimulator ()
    curriculum =bool (train_cfg .get ("industrial_curriculum",True ))
    p_cur =float (train_cfg .get ("curriculum_prob",0.5 ))
    cur_modes =train_cfg .get ("curriculum_modes")
    cur_weights =train_cfg .get ("curriculum_mode_weights")
    num_classes =int ((cfg .get ("raid")or {}).get ("num_classes",1 )or 1 )
    ignore_index =int (train_cfg .get ("ignore_index",255 ))
    log_every =int (train_cfg .get ("log_every",1 ))
    print_every =int (train_cfg .get ("print_every",20 ))
    eval_every_epochs =int (train_cfg .get ("eval_every_epochs",eval_cfg .get ("every_epochs",5 )))
    eval_max_batches =int (train_cfg .get ("eval_max_batches",eval_cfg .get ("max_batches",0 )))
    val_threshold =float (eval_cfg .get ("threshold",train_cfg .get ("threshold",0.40 )))
    selection_metric =str (eval_cfg .get ("selection_metric","mdice")).strip ().lower ()
    _ =tta_from_dict (eval_cfg .get ("tta",{"enable":False }))
    if is_main :
        print (
        f"[eval] protocol=mmseg selection={selection_metric } "
        f"threshold={val_threshold } metrics=mIoU/mDice/mFscore"
        )
        if curriculum :
            modes_s =",".join (cur_modes )if cur_modes else "default4"
            print (f"[train] curriculum p={p_cur } modes={modes_s }")

    aug_cfg =train_cfg .get ("augment",True )
    if aug_cfg is False :
        batch_aug =None 
    elif isinstance (aug_cfg ,dict ):
        batch_aug =BatchAugmentor (aug_cfg ,p =float (aug_cfg .get ("p",1.0 )))
    else :
        batch_aug =BatchAugmentor ({})

    ohm_cfg =ohm_from_dict (train_cfg .get ("ohm",{"enable":True ,"keep_ratio":0.25 }))
    criterion =OHMLoss (ohm_cfg ,num_classes =num_classes ,ignore_index =ignore_index )
    loss_cfg =cfg .get ("loss",{})or {}
    lambda_fusion_budget =float (loss_cfg .get ("lambda_fusion_budget",0.0 ))
    fusion_budget_target =float (loss_cfg .get ("fusion_budget_target",0.45 ))
    if is_main :
        if ohm_cfg .enable :
            print (f"[train] OHM on keep_ratio={ohm_cfg .keep_ratio } min_kept={ohm_cfg .min_kept }")
        else :
            print ("[train] OHM off (full-pixel loss)")
        if lambda_fusion_budget >0 :
            print (
            f"[train] ACMA fusion budget on lambda={lambda_fusion_budget } "
            f"target={fusion_budget_target }"
            )
        print (
        f"[train] epochs={int (train_cfg .get ('epochs',1 ))} "
        f"eval_every_epochs={eval_every_epochs } eval_max_batches={eval_max_batches or 'all'}"
        )

    out =resolve_output_dir (
    train_cfg ,
    default ="experiments/smoke"if args .smoke else "experiments/raidnet",
    )
    csv_path =out /str (train_cfg .get ("csv_name","train_log.csv"))
    csv_log :Optional [CsvLogger ]=CsvLogger (csv_path )if is_main else None 
    if is_main :
        print (f"[train] csv → {csv_path }")
        from model .modules .fitconv import FiTConv2d 
        from model .backbone .dis .dis import AERBlock 

        trunk =unwrap_model (model ).backbone 
        sampling =[m for m in trunk .modules ()if isinstance (m ,FiTConv2d )]
        routes =[m for m in trunk .modules ()if isinstance (m ,AERBlock )]
        audit ={
        "experiment":cfg .get ("experiment",{}),
        "seed":seed ,
        "initialization":"random",
        "smoke":bool (args .smoke ),
        "status":"running",
        "world_size":world ,
        "config_file":str (args .config .resolve ()),
        "config_sha256":hashlib .sha256 (args .config .read_bytes ()).hexdigest (),
        "data_file":str (args .data .resolve ())if args .data else None ,
        "data_sha256":hashlib .sha256 (args .data .read_bytes ()).hexdigest ()if args .data else None ,
        "output_dir":str (out .resolve ()),
        "actual_modules":{
        "dlsc_count":len (sampling ),
        "dlsc_direction_mixing":sorted ({bool (m .direction_adaptive )for m in sampling }),
        "dlsc_learn_offsets":sorted ({bool (m .learn_offsets )for m in sampling }),
        "dlsc_points":sorted ({int (m .num_points )for m in sampling }),
        "sra_count":len (routes ),
        "sra_direction_mode":sorted ({m .sra_direction_mode for m in routes }),
        "sra_suppression":sorted ({not m .force_no_suppress for m in routes }),
        "hdr_levels":sorted (trunk .crack_layer_refine_levels )if getattr (trunk ,"use_crack_layer_refine",False )else [],
        "fusion_mode":getattr (trunk ,"fusion_mode",None ),
        },
        }
        (out /"run_manifest.json").write_text (json .dumps (audit ,indent =2 )+"\n",encoding ="utf-8")
        (out /"resolved_config.yaml").write_text (yaml .safe_dump (cfg ,sort_keys =False ),encoding ="utf-8")
        print ("[modules] "+json .dumps (audit ["actual_modules"]))

    def current_lr ()->float :
        return float (opt .param_groups [0 ]["lr"])

    def apply_curriculum (x ):
        if not curriculum :
            return x 
        return sim .random_train_aug (x ,p =p_cur ,modes =cur_modes ,mode_weights =cur_weights )

    def log_csv (**kwargs )->None :
        if csv_log is not None :
            csv_log .log (**kwargs )

    def say (*a ,**k )->None :
        if is_main :
            k .setdefault ("flush",True )
            print (*a ,**k )

    eff_cfg =train_cfg .get ("efficiency",{})
    if eff_cfg is False :
        measure_eff =False 
        eff_cfg ={}
    elif not isinstance (eff_cfg ,dict ):
        measure_eff =bool (eff_cfg )
        eff_cfg ={}
    else :
        measure_eff =bool (eff_cfg .get ("enable",True ))
    if args .smoke :
        measure_eff =False 
    efficiency_stats :Dict [str ,Any ]={}
    if measure_eff and is_main :
        try :
            efficiency_stats =measure_efficiency (
            unwrap_model (model ),
            device =device ,
            input_size =_resolve_efficiency_input_size (cfg ,train_cfg ),
            batch_size =int (eff_cfg .get ("batch_size",1 )),
            warmup =int (eff_cfg .get ("warmup",10 if device .type =="cpu"else 20 )),
            iters =int (eff_cfg .get ("iters",20 if device .type =="cpu"else 50 )),
            measure_deploy =bool (eff_cfg .get ("measure_deploy",device .type =="cuda")),
            )
            eff_path =save_efficiency_json (efficiency_stats ,out /"efficiency.json")
            print (f"[efficiency] {format_efficiency_line (efficiency_stats )}")
            print (f"[efficiency] saved {eff_path }")
            log_csv (
            epoch =-1 ,
            step =0 ,
            loss =float ("nan"),
            lr =current_lr (),
            params_M =efficiency_stats .get ("params_M"),
            gflops =efficiency_stats .get ("gflops"),
            latency_ms =efficiency_stats .get ("latency_ms"),
            )
        except Exception as exc :
            print (f"[efficiency] WARN measure failed: {exc }")
    if ddp :
        dist .barrier ()

    best_score :Optional [float ]=None 

    try :
        if args .smoke :
            steps =max (args .max_steps ,3 )
            for step in range (1 ,steps +1 ):
                x =torch .randn (2 ,6 ,128 ,128 ,device =device )
                if num_classes <=1 :
                    y =(torch .rand (2 ,1 ,128 ,128 ,device =device )>0.85 ).float ()
                else :
                    y =torch .randint (0 ,num_classes ,(2 ,128 ,128 ),device =device )
                if batch_aug is not None :
                    x ,y =batch_aug (x ,y )
                x =apply_curriculum (x )
                model_out =model (x ,return_aux =True )
                if isinstance (model_out ,(tuple ,list )):
                    logits =model_out [0 ]
                    model_aux =model_out [1 ]if len (model_out )>1 else None 
                else :
                    logits ,model_aux =model_out ,None 
                if num_classes <=1 :
                    if y .ndim ==3 :
                        y =y .unsqueeze (1 )
                    y =y .float ()
                else :
                    if y .ndim ==4 :
                        y =y .squeeze (1 )
                loss =criterion (logits ,y )
                budget_loss ,_ =fusion_budget_loss (
                extract_fusion_stats (model_aux ),
                fusion_budget_target ,
                )
                if budget_loss is not None and lambda_fusion_budget >0 :
                    loss =loss +lambda_fusion_budget *budget_loss 
                opt .zero_grad ()
                loss .backward ()
                opt .step ()
                loss_v =float (loss .detach ())
                if log_every <=1 or step %log_every ==0 :
                    log_csv (epoch =0 ,step =step ,loss =loss_v ,lr =current_lr ())
                say (f"[smoke] step={step } loss={loss_v :.4f}")
            if is_main :
                save_ckpt (out /"smoke.pt",model ,cfg ,opt ,0 ,steps ,efficiency =efficiency_stats )
                print (f"[smoke] saved {out /'smoke.pt'}")
            return 

        if "dataset"not in cfg or "root"not in cfg ["dataset"]:
            raise SystemExit ("Missing dataset.root — pass --data data/config/<name>.yaml")

        cfg ["dataset"]["root"]=str (_resolve_path (Path (cfg ["dataset"]["root"])))
        train_ds =build_dataset (cfg ,split ="train")
        try :
            val_ds =build_dataset (cfg ,split ="val")
        except Exception as exc :
            say (f"[train] WARN val set unavailable ({exc }); training without eval/best")
            val_ds =None 

        nw =int (cfg ["dataset"].get ("num_workers",0 ))
        bs =int (cfg ["dataset"].get ("batch_size",4 ))
        sampler =None 
        if ddp :
            sampler =DistributedSampler (
            train_ds ,num_replicas =world ,rank =rank ,shuffle =True ,seed =seed 
            )
        loader =DataLoader (
        train_ds ,
        batch_size =bs ,
        shuffle =sampler is None ,
        sampler =sampler ,
        num_workers =nw ,
        pin_memory =device .type =="cuda",
        drop_last =ddp ,
        )
        val_loader =None 
        if val_ds is not None and is_main :
            val_loader =DataLoader (
            val_ds ,
            batch_size =bs ,
            shuffle =False ,
            num_workers =nw ,
            pin_memory =device .type =="cuda",
            )

        epochs =int (train_cfg .get ("epochs",1 ))
        max_steps =args .max_steps 
        step =0 

        def maybe_eval (epoch :int ,force :bool =False )->Optional [dict ]:
            nonlocal best_score 
            do =force or (eval_every_epochs >0 and (epoch +1 )%eval_every_epochs ==0 )
            if val_loader is None or not is_main :
                if ddp :
                    dist .barrier ()
                return None 
            if not do :
                if ddp :
                    dist .barrier ()
                return None 
            metrics =evaluate_loader (
            unwrap_model (model ),
            val_loader ,
            device ,
            num_classes =num_classes ,
            threshold =val_threshold ,
            ignore_index =ignore_index ,
            max_batches =eval_max_batches ,
            selection_metric =selection_metric ,
            )
            score =float (metrics ["val_score"])
            is_best =better_score (score ,best_score ,higher_is_better =True )
            if is_best :
                best_score =score 
                save_ckpt (
                out /"best.pt",
                model ,
                cfg ,
                opt ,
                epoch ,
                step ,
                metrics ,
                efficiency =efficiency_stats ,
                )
                print (f"[val] NEW BEST {metrics .get ('val_selection','val_score')}={score :.4f} → {out /'best.pt'}")
            keys =("val_mdice","val_miou","val_mfscore","val_aacc","val_f1","val_iou","val_score")
            parts =[f"{k }={metrics [k ]:.4f}"for k in keys if k in metrics ]
            print (f"[val] epoch={epoch } step={step } "+" ".join (parts ))
            log_csv (
            epoch =epoch ,
            step =step ,
            loss =float ("nan"),
            lr =current_lr (),
            val_score =score ,
            val_mdice =metrics .get ("val_mdice"),
            val_miou =metrics .get ("val_miou"),
            val_mfscore =metrics .get ("val_mfscore"),
            val_aacc =metrics .get ("val_aacc"),
            val_f1 =metrics .get ("val_f1"),
            val_iou =metrics .get ("val_iou"),
            is_best =int (is_best ),
            )
            if ddp :
                dist .barrier ()
            return metrics 

        for epoch in range (epochs ):
            model .train ()
            if sampler is not None :
                sampler .set_epoch (epoch )
            for batch in loader :
                x =batch ["image"].to (device ,non_blocking =True )
                mask =batch ["mask"].to (device ,non_blocking =True )
                if batch_aug is not None :
                    x ,mask =batch_aug (x ,mask )
                x =apply_curriculum (x )
                model_out =model (x ,return_aux =True )
                if isinstance (model_out ,(tuple ,list )):
                    logits =model_out [0 ]
                    model_aux =model_out [1 ]if len (model_out )>1 else None 
                else :
                    logits ,model_aux =model_out ,None 
                if num_classes <=1 :
                    if mask .ndim ==3 :
                        mask =mask .unsqueeze (1 ).float ()
                    else :
                        mask =mask .float ()
                    if mask .max ()>1.5 :
                        mask =(mask >0 ).float ()
                else :
                    if mask .ndim ==4 :
                        mask =mask .squeeze (1 )
                loss =criterion (logits ,mask )
                budget_loss ,_ =fusion_budget_loss (
                extract_fusion_stats (model_aux ),
                fusion_budget_target ,
                )
                if budget_loss is not None and lambda_fusion_budget >0 :
                    loss =loss +lambda_fusion_budget *budget_loss 
                opt .zero_grad ()
                loss .backward ()
                opt .step ()
                step +=1 
                loss_v =float (loss .detach ())
                if log_every <=1 or step %log_every ==0 :
                    log_csv (epoch =epoch ,step =step ,loss =loss_v ,lr =current_lr ())
                if print_every >0 and step %print_every ==0 :
                    say (f"epoch={epoch } step={step } loss={loss_v :.4f}")
                if max_steps and step >=max_steps :
                    say ("[train] hit max_steps")
                    maybe_eval (epoch ,force =True )
                    if is_main :
                        save_ckpt (
                        out /"last.pt",
                        model ,
                        cfg ,
                        opt ,
                        epoch ,
                        step ,
                        efficiency =efficiency_stats ,
                        )
                        print (f"[train] saved {out /'last.pt'}")
                        if best_score is not None :
                            print (f"[train] best_score={best_score :.4f}")
                    return 

            maybe_eval (epoch ,force =(epoch ==epochs -1 ))

        if is_main :
            save_ckpt (
            out /"last.pt",
            model ,
            cfg ,
            opt ,
            epochs -1 ,
            step ,
            efficiency =efficiency_stats ,
            )
            print (f"[train] saved {out /'last.pt'}")
            if best_score is not None :
                print (f"[train] best_score={best_score :.4f} @ {out /'best.pt'}")
            print (f"[train] csv saved {csv_path }")
            if efficiency_stats :
                print (f"[train] efficiency → {out /'efficiency.json'}")
            audit ["status"]="completed"
            audit ["completed_epochs"]=epochs 
            audit ["steps"]=step 
            (out /"run_manifest.json").write_text (json .dumps (audit ,indent =2 )+"\n",encoding ="utf-8")
    finally :
        if csv_log is not None :
            csv_log .close ()
        if ddp and dist .is_initialized ():
            dist .barrier ()
            dist .destroy_process_group ()


if __name__ =="__main__":
    main ()
