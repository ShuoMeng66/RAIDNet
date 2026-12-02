"""Test-Time Augmentation (TTA) for RAID-Net segmentation.

Applies geometric transforms → model → inverse transforms → average.
Supports binary logits ``(B,1,H,W)`` and multiclass ``(B,C,H,W)``.
"""

from __future__ import annotations 

from dataclasses import dataclass 
from typing import Callable ,Dict ,List ,Optional ,Sequence ,Tuple ,Union 

import torch 
import torch .nn .functional as F 

from utils .augment import hflip ,rot90 ,vflip 


Tensor =torch .Tensor 
ForwardFn =Callable [[Tensor ],Tensor ]


@dataclass 
class TTAConfig :
    """Which views to ensemble at test time."""

    enable :bool =True 
    hflip :bool =True 
    vflip :bool =False 
    rot90 :bool =False # also 180/270 if True
    scales :Tuple [float ,...]=(1.0 ,)# e.g. (0.75, 1.0, 1.25)
    average :str ="prob"# "prob" | "logit"


def tta_from_dict (cfg_dict :Optional [Dict ]=None )->TTAConfig :
    d =dict (cfg_dict or {})
    known ={f .name for f in TTAConfig .__dataclass_fields__ .values ()}
    kwargs ={k :v for k ,v in d .items ()if k in known }
    if "scales"in kwargs and isinstance (kwargs ["scales"],(list ,tuple )):
        kwargs ["scales"]=tuple (float (s )for s in kwargs ["scales"])
    return TTAConfig (**kwargs )


def _to_prob (logits :Tensor )->Tensor :
    if logits .shape [1 ]==1 :
        return torch .sigmoid (logits )
    return torch .softmax (logits ,dim =1 )


def _from_prob (prob :Tensor ,as_logit :bool )->Tensor :
    if not as_logit :
        return prob 
        # map back to logits for optional downstream BCE-with-logits
    eps =1e-6 
    if prob .shape [1 ]==1 :
        p =prob .clamp (eps ,1 -eps )
        return torch .log (p )-torch .log (1 -p )
    p =prob .clamp (eps ,1.0 )
    return torch .log (p )


def _scale (x :Tensor ,scale :float )->Tensor :
    if abs (scale -1.0 )<1e-6 :
        return x 
    h ,w =x .shape [-2 :]
    nh ,nw =max (8 ,int (round (h *scale ))),max (8 ,int (round (w *scale )))
    return F .interpolate (x ,size =(nh ,nw ),mode ="bilinear",align_corners =False )


def _rescale_to (pred :Tensor ,size_hw :Tuple [int ,int ],nearest :bool =False )->Tensor :
    if pred .shape [-2 :]==size_hw :
        return pred 
    mode ="nearest"if nearest else "bilinear"
    kw ={}if nearest else {"align_corners":False }
    return F .interpolate (pred ,size =size_hw ,mode =mode ,**kw )


def _invert_geo (pred :Tensor ,name :str )->Tensor :
    """Invert geometric transform applied to the input before forward."""
    if name =="identity":
        return pred 
    if name =="hflip":
        out ,_ =hflip (pred ,None )
        return out 
    if name =="vflip":
        out ,_ =vflip (pred ,None )
        return out 
    if name .startswith ("rot90_"):
        k =int (name .split ("_")[1 ])
        # forward was rot90(k); inverse is rot90(-k) == rot90(4-k)
        out ,_ =rot90 (pred ,(4 -k )%4 ,None )
        return out 
    raise ValueError (f"Unknown TTA view: {name }")


def build_views (cfg :TTAConfig )->List [str ]:
    views =["identity"]
    if not cfg .enable :
        return views 
    if cfg .hflip :
        views .append ("hflip")
    if cfg .vflip :
        views .append ("vflip")
    if cfg .rot90 :
        views .extend (["rot90_1","rot90_2","rot90_3"])
    return views 


@torch .no_grad ()
def predict_tta (
model :torch .nn .Module ,
x :Tensor ,
cfg :Optional [Union [TTAConfig ,Dict ]]=None ,
forward_fn :Optional [ForwardFn ]=None ,
)->Tensor :
    """Run TTA and return averaged prediction (prob or logit per ``cfg.average``).

    Parameters
    ----------
    model : nn.Module
        RAID-Net or any module returning logits ``(B,C,H,W)``.
    x : Tensor
        Input ``(B,6,H,W)``.
    cfg : TTAConfig or dict
    forward_fn : optional override ``fn(x)->logits``
    """
    if isinstance (cfg ,dict )or cfg is None :
        cfg =tta_from_dict (cfg )
    assert isinstance (cfg ,TTAConfig )

    def _fwd (inp :Tensor )->Tensor :
        if forward_fn is not None :
            out =forward_fn (inp )
        else :
            out =model (inp )
        if isinstance (out ,(tuple ,list )):
            out =out [0 ]
        return out 

    if not cfg .enable :
        logits =_fwd (x )
        return _to_prob (logits )if cfg .average =="prob"else logits 

    h0 ,w0 =x .shape [-2 :]
    views =build_views (cfg )
    scales =cfg .scales if cfg .scales else (1.0 ,)
    acc :Optional [Tensor ]=None 
    n =0 

    for scale in scales :
        xs =_scale (x ,float (scale ))
        for name in views :
            if name =="identity":
                xv =xs 
            elif name =="hflip":
                xv ,_ =hflip (xs ,None )
            elif name =="vflip":
                xv ,_ =vflip (xs ,None )
            elif name .startswith ("rot90_"):
                k =int (name .split ("_")[1 ])
                xv ,_ =rot90 (xs ,k ,None )
            else :
                continue 
            logits =_fwd (xv )
            pred =_to_prob (logits )if cfg .average =="prob"else logits 
            pred =_invert_geo (pred ,name )
            pred =_rescale_to (pred ,(h0 ,w0 ),nearest =False )
            acc =pred if acc is None else acc +pred 
            n +=1 

    assert acc is not None and n >0 
    avg =acc /float (n )
    if cfg .average =="prob":
        return avg 
    return avg 


class TTAWrapper (torch .nn .Module ):
    """Wrap a model so ``forward`` uses TTA when ``enabled``."""

    def __init__ (self ,model :torch .nn .Module ,cfg :Optional [Union [TTAConfig ,Dict ]]=None ):
        super ().__init__ ()
        self .model =model 
        self .cfg =tta_from_dict (cfg )if not isinstance (cfg ,TTAConfig )else cfg 

    def forward (self ,x :Tensor )->Tensor :
        if self .training or not self .cfg .enable :
            out =self .model (x )
            if isinstance (out ,(tuple ,list )):
                return out [0 ]
            return out 
            # Return logits-compatible tensor for thresholding downstream
        cfg =TTAConfig (
        enable =True ,
        hflip =self .cfg .hflip ,
        vflip =self .cfg .vflip ,
        rot90 =self .cfg .rot90 ,
        scales =self .cfg .scales ,
        average ="logit"if self .cfg .average =="logit"else "prob",
        )
        return predict_tta (self .model ,x ,cfg )

    def switch_to_deploy (self ):
        if hasattr (self .model ,"switch_to_deploy"):
            self .model .switch_to_deploy ()
        return self 


__all__ =[
"TTAConfig",
"TTAWrapper",
"build_views",
"predict_tta",
"tta_from_dict",
]
