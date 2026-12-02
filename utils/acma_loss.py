"""Loss helpers for the ACMA/SRA route."""

from __future__ import annotations 

from typing import Any ,Dict ,Iterable ,Optional ,Tuple 

import torch 
import torch .nn .functional as F 


def extract_fusion_stats (aux :Any )->list [Dict [str ,torch .Tensor ]]:
    """Read DIS fusion statistics from RAIDNet's nested auxiliary output."""
    if not isinstance (aux ,dict ):
        return []
    backbone_aux =aux .get ("backbone_aux",aux )
    if not isinstance (backbone_aux ,dict ):
        return []
    stats =backbone_aux .get ("fusion_stats",[])
    return list (stats )if isinstance (stats ,(list ,tuple ))else []


def fusion_budget_loss (
fusion_stats :Iterable [Dict [str ,torch .Tensor ]],
budget_target :float ,
)->Tuple [Optional [torch .Tensor ],Optional [torch .Tensor ]]:
    """Penalize fusion activity above the target budget."""
    trigger_rates =[]
    for stats in fusion_stats or []:
        if not isinstance (stats ,dict ):
            continue 
        rate =stats .get ("trigger_rate")
        if rate is not None :
            trigger_rates .append (rate .float ())
    if not trigger_rates :
        return None ,None 
    mean_rate =torch .stack (trigger_rates ).mean ()
    target =torch .as_tensor (
    float (budget_target ),
    dtype =mean_rate .dtype ,
    device =mean_rate .device ,
    )
    return F .relu (mean_rate -target ).pow (2 ),mean_rate 


__all__ =["extract_fusion_stats","fusion_budget_loss"]
