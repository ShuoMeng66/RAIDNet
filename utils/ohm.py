"""Online Hard Mining (OHM / OHEM) for dense segmentation.

Keeps the hardest pixels (top-k fraction or loss threshold) when averaging
pixel-wise CE/BCE; soft Dice remains computed on the full map (optional).
"""

from __future__ import annotations 

from dataclasses import dataclass 
from typing import Dict ,Optional ,Tuple ,Union 

import torch 
import torch .nn .functional as F 

from utils .loss import dice_loss_binary 


@dataclass 
class OHMConfig :
    """Online Hard Mining hyper-parameters."""

    enable :bool =True 
    # Keep this fraction of hardest valid pixels (0 < keep <= 1)
    keep_ratio :float =0.25 
    # Also keep any pixel with loss >= thresh (after reduction=none)
    min_kept :int =256 
    thresh :Optional [float ]=None # e.g. 0.7 for BCE; None = top-k only
    # Weight of hard pixel CE/BCE vs full-map Dice
    hard_weight :float =1.0 
    dice_weight :float =1.0 


def ohm_from_dict (cfg_dict :Optional [Dict ]=None )->OHMConfig :
    d =dict (cfg_dict or {})
    if d .get ("enable")is False :
        return OHMConfig (enable =False )
    known ={f .name for f in OHMConfig .__dataclass_fields__ .values ()}
    kwargs ={k :v for k ,v in d .items ()if k in known }
    return OHMConfig (**kwargs )


def _select_hard (
pixel_loss :torch .Tensor ,
valid :torch .Tensor ,
cfg :OHMConfig ,
)->torch .Tensor :
    """Return boolean mask of hard pixels (same shape as ``pixel_loss``).

    ``pixel_loss`` / ``valid``: flattened ``(N,)`` or spatial ``(B,H,W)`` / ``(B,1,H,W)``.
    """
    loss =pixel_loss .reshape (-1 )
    val =valid .reshape (-1 ).bool ()
    n_valid =int (val .sum ().item ())
    if n_valid ==0 :
        return val 

    keep =max (int (cfg .min_kept ),int (round (n_valid *float (cfg .keep_ratio ))))
    keep =min (keep ,n_valid )

    hard =torch .zeros_like (val )
    valid_loss =loss [val ]

    if cfg .thresh is not None :
        above =valid_loss >=float (cfg .thresh )
        n_above =int (above .sum ().item ())
        if n_above >=keep :
        # enough hard by threshold
            idx =torch .nonzero (val ,as_tuple =False ).view (-1 )
            hard_idx =idx [above ]
            hard [hard_idx ]=True 
            return hard .view_as (pixel_loss )

            # top-k among valid
    topk =torch .topk (valid_loss ,k =keep ,largest =True ,sorted =False ).indices 
    idx =torch .nonzero (val ,as_tuple =False ).view (-1 )
    hard [idx [topk ]]=True 
    return hard .view_as (pixel_loss )


def ohm_bce (
logits :torch .Tensor ,
mask :torch .Tensor ,
cfg :OHMConfig ,
)->Tuple [torch .Tensor ,Dict [str ,float ]]:
    """Binary OHM: hard-pixel BCE + full-map Dice."""
    if mask .ndim ==3 :
        mask =mask .unsqueeze (1 )
    mask =mask .float ()
    # per-pixel BCE
    pixel =F .binary_cross_entropy_with_logits (logits ,mask ,reduction ="none")
    if pixel .shape [1 ]!=1 :
        pixel =pixel .mean (dim =1 ,keepdim =True )
    valid =torch .ones_like (pixel ,dtype =torch .bool )

    if not cfg .enable :
        bce =pixel .mean ()
        hard =valid 
    else :
        hard =_select_hard (pixel ,valid ,cfg )
        bce =pixel [hard ].mean ()if hard .any ()else pixel .mean ()

    dice =dice_loss_binary (logits ,mask )
    loss =float (cfg .hard_weight )*bce +float (cfg .dice_weight )*dice 
    stats ={
    "ohm_bce":float (bce .detach ()),
    "ohm_dice":float (dice .detach ()),
    "ohm_keep":float (hard .float ().mean ().detach ()),
    }
    return loss ,stats 


def ohm_ce (
logits :torch .Tensor ,
mask :torch .Tensor ,
num_classes :int ,
cfg :OHMConfig ,
ignore_index :int =255 ,
)->Tuple [torch .Tensor ,Dict [str ,float ]]:
    """Multiclass OHM: hard-pixel CE + soft Dice on valid pixels."""
    if mask .ndim ==4 :
        mask =mask .squeeze (1 )
    mask_long =mask .long ()
    pixel =F .cross_entropy (logits ,mask_long ,reduction ="none",ignore_index =ignore_index )
    valid =mask_long !=ignore_index 

    if not cfg .enable :
        ce =pixel [valid ].mean ()if valid .any ()else logits .new_tensor (0.0 )
        hard =valid 
    else :
        hard =_select_hard (pixel ,valid ,cfg )
        ce =pixel [hard ].mean ()if hard .any ()else (
        pixel [valid ].mean ()if valid .any ()else logits .new_tensor (0.0 )
        )

        # Dice over valid region
    if valid .any ():
        m =mask_long .clone ()
        m [~valid ]=0 
        prob =torch .softmax (logits ,dim =1 )
        oh =F .one_hot (m .clamp (0 ,num_classes -1 ),num_classes ).permute (0 ,3 ,1 ,2 ).float ()
        vh =valid .unsqueeze (1 ).float ()
        prob =prob *vh 
        oh =oh *vh 
        dims =(0 ,2 ,3 )
        inter =(prob *oh ).sum (dims )
        den =prob .sum (dims )+oh .sum (dims )+1e-6 
        dice =1.0 -(2 *inter /den ).mean ()
    else :
        dice =logits .new_tensor (0.0 )

    loss =float (cfg .hard_weight )*ce +float (cfg .dice_weight )*dice 
    stats ={
    "ohm_ce":float (ce .detach ()),
    "ohm_dice":float (dice .detach ()),
    "ohm_keep":float (hard .float ().mean ().detach ())if cfg .enable else 1.0 ,
    }
    return loss ,stats 


def ohm_seg_loss (
logits :torch .Tensor ,
mask :torch .Tensor ,
num_classes :int =1 ,
cfg :Optional [Union [OHMConfig ,Dict ]]=None ,
ignore_index :int =255 ,
)->Tuple [torch .Tensor ,Dict [str ,float ]]:
    """Unified OHM entry: binary if ``num_classes<=1`` else multiclass."""
    if isinstance (cfg ,dict )or cfg is None :
        cfg =ohm_from_dict (cfg )
    assert isinstance (cfg ,OHMConfig )
    if num_classes <=1 :
        return ohm_bce (logits ,mask ,cfg )
    return ohm_ce (logits ,mask ,num_classes ,cfg ,ignore_index =ignore_index )


class OHMLoss (torch .nn .Module ):
    """nn.Module wrapper for config-driven OHM."""

    def __init__ (self ,cfg :Optional [Union [OHMConfig ,Dict ]]=None ,num_classes :int =1 ,ignore_index :int =255 ):
        super ().__init__ ()
        self .cfg =ohm_from_dict (cfg )if not isinstance (cfg ,OHMConfig )else cfg 
        self .num_classes =int (num_classes )
        self .ignore_index =int (ignore_index )
        self .last_stats :Dict [str ,float ]={}

    def forward (self ,logits :torch .Tensor ,mask :torch .Tensor )->torch .Tensor :
        loss ,stats =ohm_seg_loss (
        logits ,
        mask ,
        num_classes =self .num_classes ,
        cfg =self .cfg ,
        ignore_index =self .ignore_index ,
        )
        self .last_stats =stats 
        return loss 


__all__ =[
"OHMConfig",
"OHMLoss",
"ohm_bce",
"ohm_ce",
"ohm_from_dict",
"ohm_seg_loss",
]
