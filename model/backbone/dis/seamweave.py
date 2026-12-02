"""SeamWeaveConv — topology-gated H/V seam weave for elongated industrial defects.

X → entry → seam_gate mask
         → h_seam (1×k DW) ∥ v_seam (k×1 DW) → weave
         → residual + weave ⊗ mask → exit
"""

from __future__ import annotations 

from typing import Optional 

import torch 
import torch .nn as nn 
import torch .nn .functional as F 


def _seam_kernel (num_points :int )->int :
    k =max (3 ,int (num_points )*2 -3 )
    if k %2 ==0 :
        k +=1 
    return k 


class SeamWeaveConv (nn .Module ):
    """Seam-Weave Convolution (SWC) for thin elongated structures."""

    def __init__ (
    self ,
    in_channels ,
    out_channels ,
    num_points =5 ,
    stride =1 ,
    groups =1 ,
    act =True ,
    direction_adaptive =False ,
    mid_channels :Optional [int ]=None ,
    seam_kernel :Optional [int ]=None ,
    ):
        super ().__init__ ()
        del groups 
        self .in_channels =int (in_channels )
        self .out_channels =int (out_channels )
        self .stride =int (stride )
        self .direction_adaptive =bool (direction_adaptive )
        mid =int (mid_channels )if mid_channels is not None else self .out_channels 
        k =int (seam_kernel )if seam_kernel is not None else _seam_kernel (num_points )
        pad =(k -1 )//2 

        self .entry =nn .Sequential (
        nn .Conv2d (self .in_channels ,mid ,kernel_size =3 ,stride =self .stride ,padding =1 ,bias =False ),
        nn .BatchNorm2d (mid ),
        nn .SiLU (inplace =True ),
        )
        self .seam_gate =nn .Sequential (
        nn .Conv2d (mid ,mid ,kernel_size =1 ,bias =True ),
        nn .SiLU (inplace =True ),
        nn .Conv2d (mid ,mid ,kernel_size =1 ,bias =True ),
        nn .Sigmoid (),
        )
        self .direction_adapt =None 
        if self .direction_adaptive :
            self .direction_adapt =nn .Conv2d (mid ,mid ,kernel_size =1 ,bias =True )
            nn .init .zeros_ (self .direction_adapt .weight )
            nn .init .zeros_ (self .direction_adapt .bias )

        self .h_seam =nn .Conv2d (mid ,mid ,kernel_size =(1 ,k ),padding =(0 ,pad ),groups =mid ,bias =False )
        self .v_seam =nn .Conv2d (mid ,mid ,kernel_size =(k ,1 ),padding =(pad ,0 ),groups =mid ,bias =False )
        self .weave =nn .Sequential (
        nn .BatchNorm2d (mid ),
        nn .SiLU (inplace =True )if act else nn .Identity (),
        nn .Conv2d (mid ,mid ,kernel_size =3 ,padding =1 ,bias =False ),
        nn .BatchNorm2d (mid ),
        nn .SiLU (inplace =True )if act else nn .Identity (),
        nn .Conv2d (mid ,mid ,kernel_size =3 ,padding =1 ,bias =False ),
        nn .BatchNorm2d (mid ),
        )
        if mid !=self .out_channels :
            self .exit =nn .Sequential (
            nn .Conv2d (mid ,self .out_channels ,kernel_size =1 ,bias =False ),
            nn .BatchNorm2d (self .out_channels ),
            nn .SiLU (inplace =True )if act else nn .Identity (),
            )
        else :
            self .exit =nn .Identity ()

    def _seam_mask (self ,feat :torch .Tensor ,direction_prior :Optional [torch .Tensor ])->torch .Tensor :
        logits =self .seam_gate [0 ](feat )
        logits =self .seam_gate [1 ](logits )
        logits =self .seam_gate [2 ](logits )
        if self .direction_adapt is not None :
            adapt =self .direction_adapt (feat )
            if direction_prior is not None :
                if direction_prior .shape [1 ]==4 :
                    prior =direction_prior .mean (dim =1 ,keepdim =True ).expand (-1 ,feat .shape [1 ],-1 ,-1 )
                elif direction_prior .shape [1 ]==1 :
                    prior =direction_prior .expand (-1 ,feat .shape [1 ],-1 ,-1 )
                else :
                    prior =direction_prior 
                if prior .shape [-2 :]!=adapt .shape [-2 :]:
                    prior =F .interpolate (prior ,size =adapt .shape [-2 :],mode ="bilinear",align_corners =False )
                if prior .shape [1 ]!=adapt .shape [1 ]:
                    prior =prior .mean (dim =1 ,keepdim =True ).expand (-1 ,adapt .shape [1 ],-1 ,-1 )
                adapt =adapt +prior .to (dtype =adapt .dtype )
            logits =logits +adapt 
        return torch .sigmoid (logits )

    def forward (self ,x :torch .Tensor ,direction_prior :Optional [torch .Tensor ]=None )->torch .Tensor :
        feat =self .entry (x )
        mask =self ._seam_mask (feat ,direction_prior )
        woven =self .weave (self .h_seam (feat )+self .v_seam (feat ))
        return self .exit (feat +woven *mask )


def make_seamweave (
in_channels :int ,
out_channels :int ,
*,
num_points :int =5 ,
direction_adaptive :bool =True ,
seam_kernel :Optional [int ]=None ,
**_ignored ,
):
    """Build SeamWeaveConv. Extra kwargs ignored for call-site compatibility."""
    return SeamWeaveConv (
    in_channels ,
    out_channels ,
    num_points =num_points ,
    direction_adaptive =direction_adaptive ,
    seam_kernel =seam_kernel ,
    )


__all__ =["SeamWeaveConv","make_seamweave"]
