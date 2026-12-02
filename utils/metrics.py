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
    """MR = FN / (TP + FN) — industrial leak / miss rate."""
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
    (covers older checkpoints that only logged industrial rates).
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


def industrial_summary (counts :ConfusionCounts )->Dict [str ,float ]:
    precision ,recall =precision_recall (counts )
    mean =binary_mean_class_metrics (counts .tp ,counts .fp ,counts .fn ,counts .tn )
    return {
    "tp":counts .tp ,
    "fp":counts .fp ,
    "fn":counts .fn ,
    "tn":counts .tn ,
    "miss_rate":miss_rate (counts ),
    "false_alarm_rate":false_alarm_rate (counts ),
    "precision":precision ,
    "recall":recall ,
    "f1":f1_score (counts ),
    **mean ,
    }


def sweep_thresholds (
prob_maps :Sequence [np .ndarray ],
targets :Sequence [np .ndarray ],
thresholds :Optional [Sequence [float ]]=None ,
)->List [Dict [str ,float ]]:
    """Build ROC/PR-style operating points over a threshold grid."""
    if thresholds is None :
        thresholds =[round (x ,3 )for x in np .linspace (0.05 ,0.95 ,19 )]
    rows :List [Dict [str ,float ]]=[]
    for thr in thresholds :
        acc =ConfusionCounts ()
        for prob ,tgt in zip (prob_maps ,targets ):
            acc =acc .accumulate (binary_confusion (prob ,tgt ,threshold =float (thr )))
        row =industrial_summary (acc )
        row ["threshold"]=float (thr )
        rows .append (row )
    return rows 


def far_at_recall (
curve :Sequence [Dict [str ,float ]],
target_recall :float ,
)->Optional [Dict [str ,float ]]:
    """Smallest FAR among points with recall >= target_recall."""
    eligible =[r for r in curve if r .get ("recall",0.0 )>=float (target_recall )]
    if not eligible :
        return None 
    return min (eligible ,key =lambda r :r ["false_alarm_rate"])


def mr_at_far (
curve :Sequence [Dict [str ,float ]],
max_far :float ,
)->Optional [Dict [str ,float ]]:
    """Smallest MR among points with FAR <= max_far."""
    eligible =[r for r in curve if r .get ("false_alarm_rate",1.0 )<=float (max_far )]
    if not eligible :
        return None 
    return min (eligible ,key =lambda r :r ["miss_rate"])


@dataclass 
class LatencySLA :
    samples_ms :List [float ]

    def summary (self )->Dict [str ,float ]:
        arr =np .asarray (self .samples_ms ,dtype =np .float64 )
        if arr .size ==0 :
            return {
            "n":0 ,
            "mean_ms":float ("nan"),
            "p50_ms":float ("nan"),
            "p95_ms":float ("nan"),
            "fps_mean":float ("nan"),
            }
        mean_ms =float (arr .mean ())
        return {
        "n":int (arr .size ),
        "mean_ms":mean_ms ,
        "p50_ms":float (np .percentile (arr ,50 )),
        "p95_ms":float (np .percentile (arr ,95 )),
        "fps_mean":float (1000.0 /mean_ms )if mean_ms >0 else 0.0 ,
        }


def meets_fps_sla (sla :Dict [str ,float ],min_fps :float =60.0 ,use_p95 :bool =True )->bool :
    if use_p95 :
        p95 =sla .get ("p95_ms",float ("inf"))
        return bool (p95 <=(1000.0 /float (min_fps )))
    return bool (sla .get ("fps_mean",0.0 )>=float (min_fps ))


def curve_to_jsonable (curve :Iterable [Dict [str ,Any ]])->List [Dict [str ,Any ]]:
    return [dict (row )for row in curve ]


__all__ =[
"ConfusionCounts",
"LatencySLA",
"binary_confusion",
"binary_mean_class_metrics",
"curve_to_jsonable",
"enrich_binary_metrics",
"far_at_recall",
"false_alarm_rate",
"industrial_summary",
"meets_fps_sla",
"miss_rate",
"mr_at_far",
"precision_recall",
"f1_score",
"recover_confusion_from_rates",
"sweep_thresholds",
"asdict",
]
