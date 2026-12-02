"""Metrics for pavement inspection evaluation.

Extends overlap metrics with miss rate (MR), false alarm rate (FAR),
ROC/PR operating points, and latency SLA summaries.
"""

from __future__ import annotations 

from dataclasses import asdict ,dataclass 
from typing import Any ,Dict ,Iterable ,List ,Optional ,Sequence ,Tuple 

import numpy as np 


@dataclass 
class ConfusionCounts :
    tp :float =0.0 
    fp :float =0.0 
    fn :float =0.0 
    tn :float =0.0 

    def accumulate (self ,other :"ConfusionCounts")->"ConfusionCounts":
        return ConfusionCounts (
        tp =self .tp +other .tp ,
        fp =self .fp +other .fp ,
        fn =self .fn +other .fn ,
        tn =self .tn +other .tn ,
        )


def binary_confusion (
pred :np .ndarray ,
target :np .ndarray ,
threshold :float =0.5 ,
)->ConfusionCounts :
    """Pixel-wise confusion for a single mask pair (H,W) or (1,H,W)."""
    p =np .asarray (pred ).reshape (-1 )>=float (threshold )
    t =np .asarray (target ).reshape (-1 )>=0.5 
    tp =float (np .logical_and (p ,t ).sum ())
    fp =float (np .logical_and (p ,~t ).sum ())
    fn =float (np .logical_and (~p ,t ).sum ())
    tn =float (np .logical_and (~p ,~t ).sum ())
    return ConfusionCounts (tp =tp ,fp =fp ,fn =fn ,tn =tn )


def miss_rate (counts :ConfusionCounts ,eps :float =1e-8 )->float :
    """MR = FN / (TP + FN) — miss rate."""
    denom =counts .tp +counts .fn 
    return float (counts .fn /(denom +eps ))


def false_alarm_rate (counts :ConfusionCounts ,eps :float =1e-8 )->float :
    """FAR = FP / (FP + TN) — pixel-level false alarm rate."""
    denom =counts .fp +counts .tn 
    return float (counts .fp /(denom +eps ))


def precision_recall (counts :ConfusionCounts ,eps :float =1e-8 )->Tuple [float ,float ]:
    precision =float (counts .tp /(counts .tp +counts .fp +eps ))
    recall =float (counts .tp /(counts .tp +counts .fn +eps ))
    return precision ,recall 


def f1_score (counts :ConfusionCounts ,eps :float =1e-8 )->float :
    p ,r =precision_recall (counts ,eps =eps )
    return float (2.0 *p *r /(p +r +eps ))


def binary_mean_class_metrics (
tp :float ,
fp :float ,
fn :float ,
tn :float ,
eps :float =1e-8 ,
)->Dict [str ,float ]:
    """Foreground + background + mean-over-classes (mDice / mIoU)."""
    tp ,fp ,fn ,tn =float (tp ),float (fp ),float (fn ),float (tn )
    dice_fg =float (2.0 *tp /(2.0 *tp +fp +fn +eps ))
    dice_bg =float (2.0 *tn /(2.0 *tn +fp +fn +eps ))
    iou_fg =float (tp /(tp +fp +fn +eps ))
    iou_bg =float (tn /(tn +fp +fn +eps ))
    return {
    "dice_fg":dice_fg ,
    "dice_bg":dice_bg ,
    "mdice":0.5 *(dice_bg +dice_fg ),
    "iou_fg":iou_fg ,
    "iou_bg":iou_bg ,
    "miou_mean":0.5 *(iou_bg +iou_fg ),
    }


def recover_confusion_from_rates (
*,
precision :float ,
recall :float ,
miss_rate :float ,
false_alarm_rate :float ,
eps :float =1e-12 ,
)->ConfusionCounts :
    """Recover relative confusion from logged P/R/MR/FAR (scale: tp+fn = 1)."""
    p =max (float (precision ),0.0 )
    r =max (float (recall ),0.0 )
    mr =max (float (miss_rate ),0.0 )
    far =max (float (false_alarm_rate ),0.0 )
    # Normalize foreground mass to 1.
    tp =r 
    fn =mr if mr >0 else max (1.0 -r ,0.0 )
    if p <=eps :
        fp =0.0 
    else :
        fp =tp *(1.0 -p )/p 
    if far <=eps :
        tn =1e12 # essentially perfect background if FAR≈0
    else :
        tn =fp *(1.0 -far )/far 
    return ConfusionCounts (tp =tp ,fp =fp ,fn =fn ,tn =tn )


def enrich_binary_metrics (metrics :Dict [str ,float ],eps :float =1e-8 )->Dict [str ,float ]:
    """Add mmseg-style mean metrics to a binary val dict (copy).

    Prefers reconstructing from precision/recall/miss_rate/far when present
    (covers older checkpoints that only logged reduced metric sets).
    """
    out =dict (metrics )
    need =any (k not in out or out [k ]is None for k in ("val_mdice","val_miou","val_mfscore","val_aacc"))
    if not need :
        out .setdefault ("val_miou_mean",out .get ("val_miou"))
        out .setdefault ("val_score",out .get ("val_mdice"))
        return out 
    keys =("val_precision","val_recall","val_miss_rate","val_far")
    if all (k in out and out [k ]is not None for k in keys ):
        counts =recover_confusion_from_rates (
        precision =float (out ["val_precision"]),
        recall =float (out ["val_recall"]),
        miss_rate =float (out ["val_miss_rate"]),
        false_alarm_rate =float (out ["val_far"]),
        eps =eps ,
        )
        mean =binary_mean_class_metrics (counts .tp ,counts .fp ,counts .fn ,counts .tn ,eps =eps )
        # Per-class Fscore / Acc for mmseg mFscore / mAcc.
        tp ,fp ,fn ,tn =counts .tp ,counts .fp ,counts .fn ,counts .tn 
        prec_fg =float (tp /(tp +fp +eps ))
        rec_fg =float (tp /(tp +fn +eps ))
        prec_bg =float (tn /(tn +fn +eps ))
        rec_bg =float (tn /(tn +fp +eps ))
        f_fg =float (2.0 *prec_fg *rec_fg /(prec_fg +rec_fg +eps ))
        f_bg =float (2.0 *prec_bg *rec_bg /(prec_bg +rec_bg +eps ))
        aacc =float ((tp +tn )/(tp +tn +fp +fn +eps ))

        out .setdefault ("val_dice_fg",mean ["dice_fg"])
        out .setdefault ("val_dice_bg",mean ["dice_bg"])
        out .setdefault ("val_mdice",mean ["mdice"])
        out .setdefault ("val_iou_bg",mean ["iou_bg"])
        out .setdefault ("val_miou_mean",mean ["miou_mean"])
        out .setdefault ("val_miou",mean ["miou_mean"])
        out .setdefault ("val_mfscore",0.5 *(f_bg +f_fg ))
        out .setdefault ("val_mprecision",0.5 *(prec_bg +prec_fg ))
        out .setdefault ("val_mrecall",0.5 *(rec_bg +rec_fg ))
        out .setdefault ("val_macc",0.5 *(rec_bg +rec_fg ))
        out .setdefault ("val_aacc",aacc )
        out .setdefault ("val_fscore_fg",f_fg )
        out .setdefault ("val_fscore_bg",f_bg )
        out .setdefault ("val_precision_fg",prec_fg )
        out .setdefault ("val_precision_bg",prec_bg )
        out .setdefault ("val_recall_fg",rec_fg )
        out .setdefault ("val_recall_bg",rec_bg )
        if "val_iou"not in out or out ["val_iou"]is None :
            out ["val_iou"]=mean ["iou_fg"]
        if "val_f1"not in out or out ["val_f1"]is None :
            out ["val_f1"]=mean ["dice_fg"]
        out .setdefault ("val_score",out .get ("val_mdice"))
    return out 


__all__ =[
"ConfusionCounts",
"binary_confusion",
"binary_mean_class_metrics",
"enrich_binary_metrics",
"false_alarm_rate",
"miss_rate",
"precision_recall",
"f1_score",
"recover_confusion_from_rates",
"sweep_thresholds",
"asdict",
]
