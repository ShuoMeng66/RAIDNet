"""Industrial field-oriented noise / corruption simulator for RGB–IR tensors.

Input layout matches the dual-modal crack dataset:
  image[:, 0:3] = RGB detail
  image[:, 3:6] = IR stable (gray replicated to 3 channels)

Wraps and extends probe modes.
"""

from __future__ import annotations 

from typing import Dict ,Optional ,Sequence ,Union 

import torch 
import torch .nn .functional as F 


CorruptionSpec =Dict [str ,Union [str ,float ,int ,bool ]]


def _blur (x :torch .Tensor ,kernel :int )->torch .Tensor :
    k =max (1 ,int (kernel )|1 )# odd
    pad =k //2 
    weight =torch .ones (x .size (1 ),1 ,k ,k ,device =x .device ,dtype =x .dtype )/float (k *k )
    return F .conv2d (x ,weight ,padding =pad ,groups =x .size (1 ))


def _shift (x :torch .Tensor ,dy :int ,dx :int )->torch .Tensor :
    if dy ==0 and dx ==0 :
        return x 
    return torch .roll (x ,shifts =(int (dy ),int (dx )),dims =(-2 ,-1 ))


def _affine_shift (x :torch .Tensor ,max_shift :float ,max_rot_deg :float =0.0 )->torch .Tensor :
    """Small random translation (+ optional rotation) via grid_sample."""
    b ,_ ,h ,w =x .shape 
    device ,dtype =x .device ,x .dtype 
    dy =(torch .rand (b ,device =device ,dtype =dtype )*2 -1 )*(max_shift /max (h ,1 ))
    dx =(torch .rand (b ,device =device ,dtype =dtype )*2 -1 )*(max_shift /max (w ,1 ))
    rot =(torch .rand (b ,device =device ,dtype =dtype )*2 -1 )*(max_rot_deg *3.14159265 /180.0 )
    cos ,sin =torch .cos (rot ),torch .sin (rot )
    theta =torch .zeros (b ,2 ,3 ,device =device ,dtype =dtype )
    theta [:,0 ,0 ]=cos 
    theta [:,0 ,1 ]=-sin 
    theta [:,1 ,0 ]=sin 
    theta [:,1 ,1 ]=cos 
    theta [:,0 ,2 ]=dx 
    theta [:,1 ,2 ]=dy 
    grid =F .affine_grid (theta ,size =x .size (),align_corners =False )
    return F .grid_sample (x ,grid ,mode ="bilinear",padding_mode ="zeros",align_corners =False )


def apply_corruption (
image :torch .Tensor ,
mode :str ,
severity :float =1.0 ,
cfg :Optional [CorruptionSpec ]=None ,
)->torch .Tensor :
    """Apply one named industrial corruption. ``severity`` scales intensity in [0, ~2]."""
    cfg =cfg or {}
    out =image .clone ()
    s =float (max (0.0 ,severity ))
    mode =str (mode ).lower ()

    if mode in ("identity","none","clean"):
        return out 

    if mode =="rgb_drop":
        out [:,:3 ]=0 
        return out 

    if mode =="ir_drop":
        out [:,3 :6 ]=0 
        return out 

    if mode =="rgb_block":
    # Occlude a central RGB patch (camera dirt / partial block).
        _ ,_ ,h ,w =out .shape 
        rh ,rw =max (1 ,int (h *0.35 *min (s ,2.0 ))),max (1 ,int (w *0.35 *min (s ,2.0 )))
        y0 ,x0 =(h -rh )//2 ,(w -rw )//2 
        out [:,:3 ,y0 :y0 +rh ,x0 :x0 +rw ]=0 
        return out 

    if mode =="rgb_overexpose":
        gain =1.0 +1.5 *s 
        out [:,:3 ]=(out [:,:3 ]*gain ).clamp_max (out [:,:3 ].new_tensor (10.0 ))
        return out 

    if mode =="rgb_glare"or mode =="illumination_shock":
    # Multiplicative illumination shock on RGB only.
        shock =1.0 +(torch .rand (out .size (0 ),1 ,1 ,1 ,device =out .device ,dtype =out .dtype )*2 -0.5 )*s 
        out [:,:3 ]=out [:,:3 ]*shock 
        # Add localized hot-spot
        _ ,_ ,h ,w =out .shape 
        cy =torch .randint (0 ,h ,(1 ,),device =out .device ).item ()
        cx =torch .randint (0 ,w ,(1 ,),device =out .device ).item ()
        yy =torch .arange (h ,device =out .device ,dtype =out .dtype ).view (1 ,1 ,h ,1 )
        xx =torch .arange (w ,device =out .device ,dtype =out .dtype ).view (1 ,1 ,1 ,w )
        sigma =max (8.0 ,0.08 *min (h ,w )*s )
        blob =torch .exp (-((yy -cy )**2 +(xx -cx )**2 )/(2 *sigma *sigma ))
        out [:,:3 ]=out [:,:3 ]+blob *(0.8 *s )
        return out 

    if mode =="rgb_noise":
        std =float (cfg .get ("noise_std",0.08 ))*s 
        out [:,:3 ]=out [:,:3 ]+torch .randn_like (out [:,:3 ])*std 
        return out 

    if mode in ("ir_noise","thermal_noise"):
    # Sensor electronic noise + salt spikes on IR.
        std =float (cfg .get ("noise_std",0.08 ))*s 
        out [:,3 :6 ]=out [:,3 :6 ]+torch .randn_like (out [:,3 :6 ])*std 
        if s >0.5 :
            spike_mask =torch .rand_like (out [:,3 :4 ])<(0.002 *s )
            out [:,3 :6 ]=torch .where (spike_mask ,out [:,3 :6 ]+0.5 *s ,out [:,3 :6 ])
        return out 

    if mode in ("ir_drift","thermal_drift"):
    # Global bias + slow spatial ramp (NUC residual / temperature drift).
        bias =float (cfg .get ("drift_bias",0.15 ))*s 
        out [:,3 :6 ]=out [:,3 :6 ]+bias 
        _ ,_ ,h ,w =out .shape 
        ramp =torch .linspace (-1.0 ,1.0 ,w ,device =out .device ,dtype =out .dtype ).view (1 ,1 ,1 ,w )
        out [:,3 :6 ]=out [:,3 :6 ]+ramp *(0.1 *s )
        return out 

    if mode in ("ir_shift","vibration_shift"):
        max_shift =int (cfg .get ("max_shift",8 ))
        mag =max (1 ,int (round (max_shift *s )))
        dy =int (torch .randint (-mag ,mag +1 ,(1 ,)).item ())
        dx =int (torch .randint (-mag ,mag +1 ,(1 ,)).item ())
        out [:,3 :6 ]=_shift (out [:,3 :6 ],dy ,dx )
        return out 

    if mode in ("vibration_affine","misalign_affine"):
        max_shift =float (cfg .get ("max_shift",12 ))*s 
        max_rot =float (cfg .get ("max_rot_deg",2.0 ))*s 
        out [:,3 :6 ]=_affine_shift (out [:,3 :6 ],max_shift =max_shift ,max_rot_deg =max_rot )
        return out 

    if mode =="rgb_blur":
        k =int (cfg .get ("blur_kernel",5 ))
        k =max (3 ,int (round (k *max (s ,0.5 )))|1 )
        out [:,:3 ]=_blur (out [:,:3 ],k )
        return out 

    if mode =="ir_blur":
        k =int (cfg .get ("blur_kernel",5 ))
        k =max (3 ,int (round (k *max (s ,0.5 )))|1 )
        out [:,3 :6 ]=_blur (out [:,3 :6 ],k )
        return out 

    if mode =="dual_degrade":
        out =apply_corruption (out ,"rgb_glare",severity =0.7 *s ,cfg =cfg )
        out =apply_corruption (out ,"thermal_noise",severity =0.7 *s ,cfg =cfg )
        out =apply_corruption (out ,"vibration_shift",severity =0.5 *s ,cfg =cfg )
        return out 

    raise ValueError (f"Unknown industrial corruption mode: {mode }")


DEFAULT_INDUSTRIAL_MODES :Sequence [str ]=(
"clean",
"thermal_noise",
"thermal_drift",
"vibration_shift",
"vibration_affine",
"rgb_glare",
"illumination_shock",
"rgb_block",
"rgb_overexpose",
"rgb_drop",
"ir_drop",
"dual_degrade",
)

# Historical 84.87 / A0-curriculum default (no modality drop). New prior main yaml lists 6 modes.
DEFAULT_TRAIN_CURRICULUM_MODES :Sequence [str ]=(
"thermal_noise",
"thermal_drift",
"vibration_shift",
"rgb_glare",
)


def severity_ladder (mode :str ,levels :Sequence [float ]=(0.5 ,1.0 ,1.5 ,2.0 ))->Sequence [CorruptionSpec ]:
    return [{"mode":mode ,"severity":float (lv )}for lv in levels ]


class IndustrialNoiseSimulator :
    """Callable simulator used by evaluation / training augmentation."""

    def __init__ (self ,default_cfg :Optional [CorruptionSpec ]=None ):
        self .default_cfg =dict (default_cfg or {})

    def __call__ (
    self ,
    image :torch .Tensor ,
    mode :str ="thermal_noise",
    severity :float =1.0 ,
    **overrides ,
    )->torch .Tensor :
        cfg ={**self .default_cfg ,**overrides }
        return apply_corruption (image ,mode =mode ,severity =severity ,cfg =cfg )

    def random_train_aug (
    self ,
    image :torch .Tensor ,
    p :float =0.5 ,
    modes :Optional [Sequence [str ]]=None ,
    severity_range :tuple =(0.3 ,1.2 ),
    mode_weights :Optional [Sequence [float ]]=None ,
    )->torch .Tensor :
        if torch .rand (())>=float (p ):
            return image 
        pool =list (modes or DEFAULT_TRAIN_CURRICULUM_MODES )
        if mode_weights is not None :
            w =torch .tensor ([float (v )for v in mode_weights ],dtype =torch .float32 )
            if int (w .numel ())!=len (pool ):
                raise ValueError ("mode_weights length must match modes")
            idx =int (torch .multinomial (w ,1 ).item ())
        else :
            idx =int (torch .randint (0 ,len (pool ),(1 ,)).item ())
        lo ,hi =severity_range 
        sev =float (torch .empty (1 ).uniform_ (lo ,hi ).item ())
        return self (image ,mode =pool [idx ],severity =sev )


__all__ =[
"DEFAULT_INDUSTRIAL_MODES",
"DEFAULT_TRAIN_CURRICULUM_MODES",
"IndustrialNoiseSimulator",
"apply_corruption",
"severity_ladder",
]
