"""Periodic validation helpers (GPU-side metrics, no per-image CPU roundtrips).

Binary Crack900 eval mirrors mmseg ``IoUMetric`` / ``CSVIoUMetric``:
``mIoU``, ``mDice``, ``mFscore`` are means over {background, crack}.
Selection defaults to ``val_mdice`` (mmseg ``save_best='mDice'``).
"""

from __future__ import annotations 

from typing import Dict ,List ,Optional ,Sequence 

import torch 
from torch .utils .data import DataLoader 


@torch .no_grad ()
def _prepare_mask (mask :torch .Tensor ,num_classes :int )->torch .Tensor :
    if num_classes <=1 :
        if mask .ndim ==3 :
            mask =mask .unsqueeze (1 )
        mask =mask .float ()
        if mask .max ()>1.5 :
            mask =(mask >0 ).float ()
        return mask 
    if mask .ndim ==4 :
        mask =mask .squeeze (1 )
    return mask .long ()


def _nanmean (values :Sequence [float ])->float :
    valid =[float (v )for v in values if v ==v ]
    if not valid :
        return float ("nan")
    return float (sum (valid )/len (valid ))


def _mmseg_from_hist (
inter :torch .Tensor ,
pred_area :torch .Tensor ,
label_area :torch .Tensor ,
eps :float =1e-6 ,
)->Dict [str ,float ]:
    """Build mmseg-style summary from per-class histograms (C,)."""
    c =int (inter .numel ())
    union =pred_area +label_area -inter 
    iou =(inter /(union +eps )).tolist ()
    dice =(2.0 *inter /(pred_area +label_area +eps )).tolist ()
    # Acc / Recall = intersect / label_area
    recall =(inter /(label_area +eps )).tolist ()
    precision =(inter /(pred_area +eps )).tolist ()
    fscore =[]
    for p ,r in zip (precision ,recall ):
        fscore .append (float (2.0 *p *r /(p +r +eps ))if (p +r )>0 else 0.0 )

    a_acc =float (inter .sum ()/(label_area .sum ()+eps ))
    out :Dict [str ,float ]={
    "val_aacc":a_acc ,
    "val_miou":_nanmean (iou ),
    "val_miou_mean":_nanmean (iou ),
    "val_mdice":_nanmean (dice ),
    "val_mfscore":_nanmean (fscore ),
    "val_mprecision":_nanmean (precision ),
    "val_mrecall":_nanmean (recall ),
    "val_macc":_nanmean (recall ),
    "val_batches":0.0 ,# filled by caller
    }
    # Per-class (binary naming when C==2: bg=0, fg=1)
    for i in range (c ):
        tag ="bg"if (c ==2 and i ==0 )else ("fg"if (c ==2 and i ==1 )else f"c{i }")
        out [f"val_iou_{tag }"]=float (iou [i ])
        out [f"val_dice_{tag }"]=float (dice [i ])
        out [f"val_precision_{tag }"]=float (precision [i ])
        out [f"val_recall_{tag }"]=float (recall [i ])
        out [f"val_fscore_{tag }"]=float (fscore [i ])

    if c ==2 :
    # Legacy / industrial aliases (foreground).
        out ["val_f1"]=float (fscore [1 ])
        out ["val_iou"]=float (iou [1 ])
        out ["val_dice_fg"]=float (dice [1 ])
        out ["val_dice_bg"]=float (dice [0 ])
        out ["val_iou_bg"]=float (iou [0 ])
        out ["val_precision"]=float (precision [1 ])
        out ["val_recall"]=float (recall [1 ])
        # MR / FAR from confusion (fg=1).
        tp =float (inter [1 ].item ())
        fp =float ((pred_area [1 ]-inter [1 ]).item ())
        fn =float ((label_area [1 ]-inter [1 ]).item ())
        tn =float (inter [0 ].item ())
        out ["val_miss_rate"]=float (fn /(tp +fn +eps ))
        out ["val_far"]=float (fp /(fp +tn +eps ))
    return out 


@torch .no_grad ()
def evaluate_loader (
model :torch .nn .Module ,
loader :DataLoader ,
device :torch .device ,
num_classes :int =1 ,
threshold :float =0.40 ,
ignore_index :int =255 ,
max_batches :int =0 ,
selection_metric :str ="mdice",
)->Dict [str ,float ]:
    """Run val on ``loader``. Metrics accumulated on device; returns Python floats.

    Parameters
    ----------
    max_batches :
        If >0, only evaluate this many batches (speed knob).
    selection_metric :
        ``mdice`` (default, mmseg ``save_best``), ``miou``, ``f1`` / ``fg_f1``,
        or any ``val_*`` key already in the returned dict.
    """
    model .eval ()
    thr =float (threshold )
    eps =1e-6 
    binary =int (num_classes )<=1 
    # mmseg Crack900 is 2-class; binary 1-logit models are mapped via threshold.
    n_hist =2 if binary else int (num_classes )

    inter =torch .zeros (n_hist ,device =device ,dtype =torch .float64 )
    pred_area =torch .zeros (n_hist ,device =device ,dtype =torch .float64 )
    label_area =torch .zeros (n_hist ,device =device ,dtype =torch .float64 )

    n_batches =0 
    for batch in loader :
        x =batch ["image"].to (device ,non_blocking =True )
        mask =_prepare_mask (batch ["mask"].to (device ,non_blocking =True ),num_classes )
        logits =model (x )
        if isinstance (logits ,(tuple ,list )):
            logits =logits [0 ]

        if binary :
            prob =torch .sigmoid (logits )
            pred =(prob >=thr ).to (dtype =torch .long ).view (-1 )
            tgt =(mask >=0.5 ).to (dtype =torch .long ).view (-1 )
            valid =torch .ones_like (tgt ,dtype =torch .bool )
        else :
            pred =logits .argmax (dim =1 ).view (-1 )
            tgt =mask .view (-1 )
            valid =tgt !=int (ignore_index )

        if valid .any ():
            p =pred [valid ]
            t =tgt [valid ]
            for c in range (n_hist ):
                pc =p ==c 
                tc =t ==c 
                inter [c ]+=(pc &tc ).sum ().to (dtype =torch .float64 )
                pred_area [c ]+=pc .sum ().to (dtype =torch .float64 )
                label_area [c ]+=tc .sum ().to (dtype =torch .float64 )

        n_batches +=1 
        if max_batches >0 and n_batches >=max_batches :
            break 

    model .train ()
    out =_mmseg_from_hist (inter ,pred_area ,label_area ,eps =eps )
    out ["val_batches"]=float (n_batches )
    out ["val_threshold"]=float (thr )
    out ["val_protocol"]=1.0 # marker: mmseg-style hist metrics

    # Selection (mmseg default = mDice).
    sel =str (selection_metric or "mdice").strip ().lower ()
    aliases ={
    "mdice":"val_mdice",
    "miou":"val_miou",
    "mfscore":"val_mfscore",
    "f1":"val_f1",
    "fg_f1":"val_f1",
    "fg":"val_f1",
    "iou":"val_iou",
    "aacc":"val_aacc",
    }
    key =aliases .get (sel ,sel if sel .startswith ("val_")else f"val_{sel }")
    if key not in out or out [key ]!=out [key ]:
        key ="val_mdice"
    out ["val_score"]=float (out [key ])
    out ["val_selection"]=key 
    return out 


def better_score (new :float ,best :Optional [float ],higher_is_better :bool =True )->bool :
    if best is None :
        return True 
    if higher_is_better :
        return new >best 
    return new <best 


__all__ =["evaluate_loader","better_score"]
