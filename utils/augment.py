"""RGB–IR tensor data augmentation for RAID-Net.

Layout: ``x[:, 0:3]`` = RGB, ``x[:, 3:6]`` = IR (gray×3).
Masks: binary ``(B,1,H,W)`` or multiclass ``(B,H,W)`` / ``(B,1,H,W)``.
"""

from __future__ import annotations 

from dataclasses import dataclass 
from typing import Dict ,Optional ,Tuple ,Union 

import torch 
import torch .nn .functional as F 


Tensor =torch .Tensor 
MaskT =Optional [Tensor ]


@dataclass 
class AugmentConfig :
    """Probabilities / ranges for geometric + photometric aug."""

    hflip :float =0.5 
    vflip :float =0.5 
    rot90 :float =0.25 # random k∈{1,2,3} with this prob
    scale_prob :float =0.30 
    scale_range :Tuple [float ,float ]=(0.85 ,1.15 )
    rgb_brightness :float =0.10 
    rgb_contrast :float =0.15 
    rgb_gamma_prob :float =0.25 
    rgb_gamma :Tuple [float ,float ]=(0.85 ,1.20 )
    ir_brightness :float =0.08 
    ir_contrast :float =0.12 
    ir_noise_std :float =0.02 
    ir_noise_prob :float =0.25 
    # When True, apply same geo transform to mask
    sync_mask :bool =True 


def _as_bchw_mask (mask :Tensor ,ref :Tensor )->Tuple [Tensor ,str ]:
    """Normalize mask to (B,C,H,W) for geo ops; return layout tag."""
    if mask .ndim ==3 :
        return mask .unsqueeze (1 ),"bhw"
    if mask .ndim ==4 :
        return mask ,"bchw"
    raise ValueError (f"Unsupported mask shape: {tuple (mask .shape )}")


def _restore_mask (mask :Tensor ,layout :str )->Tensor :
    if layout =="bhw":
        return mask .squeeze (1 )
    return mask 


def hflip (x :Tensor ,mask :MaskT =None )->Tuple [Tensor ,MaskT ]:
    x =torch .flip (x ,dims =[-1 ])
    if mask is not None :
        m ,layout =_as_bchw_mask (mask ,x )
        m =torch .flip (m ,dims =[-1 ])
        mask =_restore_mask (m ,layout )
    return x ,mask 


def vflip (x :Tensor ,mask :MaskT =None )->Tuple [Tensor ,MaskT ]:
    x =torch .flip (x ,dims =[-2 ])
    if mask is not None :
        m ,layout =_as_bchw_mask (mask ,x )
        m =torch .flip (m ,dims =[-2 ])
        mask =_restore_mask (m ,layout )
    return x ,mask 


def rot90 (x :Tensor ,k :int =1 ,mask :MaskT =None )->Tuple [Tensor ,MaskT ]:
    k =int (k )%4 
    if k ==0 :
        return x ,mask 
    x =torch .rot90 (x ,k ,dims =(-2 ,-1 ))
    if mask is not None :
        m ,layout =_as_bchw_mask (mask ,x )
        m =torch .rot90 (m ,k ,dims =(-2 ,-1 ))
        mask =_restore_mask (m ,layout )
    return x ,mask 


def scale_crop (x :Tensor ,scale :float ,mask :MaskT =None )->Tuple [Tensor ,MaskT ]:
    """Scale then center-crop / pad back to original H×W."""
    _ ,_ ,h ,w =x .shape 
    nh =max (8 ,int (round (h *scale )))
    nw =max (8 ,int (round (w *scale )))
    x2 =F .interpolate (x ,size =(nh ,nw ),mode ="bilinear",align_corners =False )
    if mask is not None :
        m ,layout =_as_bchw_mask (mask ,x )
        mode ="nearest"if layout =="bhw"or m .shape [1 ]==1 and m .dtype in (torch .long ,torch .int64 )else "nearest"
        # always nearest for masks
        m2 =F .interpolate (m .float (),size =(nh ,nw ),mode ="nearest")
        if m .dtype in (torch .long ,torch .int64 ):
            m2 =m2 .round ().to (m .dtype )
        else :
            m2 =m2 .to (dtype =m .dtype )
    else :
        m2 ,layout =None ,"bchw"

    def _fit (t :Tensor )->Tensor :
        th ,tw =t .shape [-2 :]
        if th >=h and tw >=w :
            y0 =(th -h )//2 
            x0 =(tw -w )//2 
            return t [...,y0 :y0 +h ,x0 :x0 +w ]
            # pad
        pad_h =max (0 ,h -th )
        pad_w =max (0 ,w -tw )
        t =F .pad (t ,(pad_w //2 ,pad_w -pad_w //2 ,pad_h //2 ,pad_h -pad_h //2 ),mode ="replicate")
        return t [...,:h ,:w ]

    x2 =_fit (x2 )
    if m2 is not None :
        m2 =_fit (m2 )
        mask =_restore_mask (m2 ,layout )
    return x2 ,mask 


def _jitter_channels (x :Tensor ,brightness :float ,contrast :float )->Tensor :
    if brightness <=0 and contrast <=0 :
        return x 
    b =1.0 
    if brightness >0 :
        b =b +(torch .rand (x .size (0 ),1 ,1 ,1 ,device =x .device ,dtype =x .dtype )*2 -1 )*brightness 
    c =1.0 
    if contrast >0 :
        c =1.0 +(torch .rand (x .size (0 ),1 ,1 ,1 ,device =x .device ,dtype =x .dtype )*2 -1 )*contrast 
    mean =x .mean (dim =(-2 ,-1 ),keepdim =True )
    return (x -mean )*c +mean +(b -1.0 )


def _gamma (x :Tensor ,gamma_range :Tuple [float ,float ])->Tensor :
    g_lo ,g_hi =gamma_range 
    g =torch .empty (x .size (0 ),1 ,1 ,1 ,device =x .device ,dtype =x .dtype ).uniform_ (g_lo ,g_hi )
    # operate in roughly [0,1]-ish; clamp negatives from normalization
    x01 =(x -x .amin (dim =(-2 ,-1 ),keepdim =True ))/(
    x .amax (dim =(-2 ,-1 ),keepdim =True )-x .amin (dim =(-2 ,-1 ),keepdim =True )+1e-6 
    )
    return torch .pow (x01 .clamp (0 ,1 ),g )


def photometric (x :Tensor ,cfg :AugmentConfig )->Tensor :
    """Independent RGB / IR photometric noise (no mask change)."""
    rgb ,ir =x [:,:3 ],x [:,3 :6 ]
    if torch .rand (1 ).item ()<0.5 :
        rgb =_jitter_channels (rgb ,cfg .rgb_brightness ,cfg .rgb_contrast )
    if cfg .rgb_gamma_prob >0 and torch .rand (1 ).item ()<cfg .rgb_gamma_prob :
        rgb =_gamma (rgb ,cfg .rgb_gamma )
    if torch .rand (1 ).item ()<0.5 :
        ir =_jitter_channels (ir ,cfg .ir_brightness ,cfg .ir_contrast )
    if cfg .ir_noise_prob >0 and cfg .ir_noise_std >0 and torch .rand (1 ).item ()<cfg .ir_noise_prob :
        ir =ir +torch .randn_like (ir )*cfg .ir_noise_std 
    return torch .cat ([rgb ,ir ],dim =1 )


def apply_augment (
x :Tensor ,
mask :MaskT =None ,
cfg :Optional [AugmentConfig ]=None ,
)->Tuple [Tensor ,MaskT ]:
    """Random train-time augmentation on a batch."""
    cfg =cfg or AugmentConfig ()
    if cfg .hflip >0 and torch .rand (1 ).item ()<cfg .hflip :
        x ,mask =hflip (x ,mask if cfg .sync_mask else None )
        if not cfg .sync_mask :
            pass 
    if cfg .vflip >0 and torch .rand (1 ).item ()<cfg .vflip :
        x ,mask =vflip (x ,mask if cfg .sync_mask else None )
    if cfg .rot90 >0 and torch .rand (1 ).item ()<cfg .rot90 :
        k =int (torch .randint (1 ,4 ,(1 ,)).item ())
        x ,mask =rot90 (x ,k ,mask if cfg .sync_mask else None )
    if cfg .scale_prob >0 and torch .rand (1 ).item ()<cfg .scale_prob :
        lo ,hi =cfg .scale_range 
        s =float (torch .empty (1 ).uniform_ (lo ,hi ).item ())
        x ,mask =scale_crop (x ,s ,mask if cfg .sync_mask else None )
    x =photometric (x ,cfg )
    return x ,mask 


def augment_from_dict (cfg_dict :Optional [Dict ]=None )->AugmentConfig :
    """Build ``AugmentConfig`` from yaml ``train.augment`` dict."""
    d =dict (cfg_dict or {})
    if d .get ("enable")is False :
        return AugmentConfig (
        hflip =0 ,
        vflip =0 ,
        rot90 =0 ,
        scale_prob =0 ,
        rgb_gamma_prob =0 ,
        ir_noise_prob =0 ,
        rgb_brightness =0 ,
        rgb_contrast =0 ,
        ir_brightness =0 ,
        ir_contrast =0 ,
        )
    known ={f .name for f in AugmentConfig .__dataclass_fields__ .values ()}
    kwargs ={k :v for k ,v in d .items ()if k in known }
    if "scale_range"in kwargs and isinstance (kwargs ["scale_range"],(list ,tuple )):
        kwargs ["scale_range"]=(float (kwargs ["scale_range"][0 ]),float (kwargs ["scale_range"][1 ]))
    if "rgb_gamma"in kwargs and isinstance (kwargs ["rgb_gamma"],(list ,tuple )):
        kwargs ["rgb_gamma"]=(float (kwargs ["rgb_gamma"][0 ]),float (kwargs ["rgb_gamma"][1 ]))
    return AugmentConfig (**kwargs )


class BatchAugmentor :
    """Callable used in the train loop: ``x, mask = aug(x, mask)``."""

    def __init__ (self ,cfg :Optional [Union [AugmentConfig ,Dict ]]=None ,p :float =1.0 ):
        if isinstance (cfg ,dict )or cfg is None :
            self .cfg =augment_from_dict (cfg )
        else :
            self .cfg =cfg 
        self .p =float (p )

    def __call__ (self ,x :Tensor ,mask :MaskT =None )->Tuple [Tensor ,MaskT ]:
        if self .p <1.0 and torch .rand (1 ).item ()>self .p :
            return x ,mask 
        return apply_augment (x ,mask ,self .cfg )


__all__ =[
"AugmentConfig",
"BatchAugmentor",
"apply_augment",
"augment_from_dict",
"hflip",
"vflip",
"rot90",
"scale_crop",
"photometric",
]
