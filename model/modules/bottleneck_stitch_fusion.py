"""Stitch-style bottleneck fusion (ACLCM): local cross-branch cues + coarse guidance."""

import torch 
import torch .nn as nn 
import torch .nn .functional as F 

from model .base import ConvBNAct 


class StitchBottleneckGuidedFusion (nn .Module ):
    """
    Runs after the main bottleneck (dual ``ConvBottleneck`` or ``AdaptiveModalityBottleneck``).

    Combines:
    - **Local cross-branch mixing** (TUNI-style): concat(d, s, d*s, |d-s|) then 1x1 + depthwise 3x3.
    - **Light semantic routing** (SGF-style): GAP+GMP statistics on concat(d, s) drive a channel gate.
    """

    def __init__ (
    self ,
    channels ,
    guidance_reduction =16 ,
    use_reparam =False ,
    deploy_reparam =False ,
    ):
        super ().__init__ ()
        c =int (channels )
        self .channels =c 
        red =max (int (guidance_reduction ),1 )
        mid_g =max ((4 *c )//red ,8 )
        self .guidance_mlp =nn .Sequential (
        nn .Linear (4 *c ,mid_g ,bias =False ),
        nn .GELU (),
        nn .Linear (mid_g ,c ,bias =False ),
        nn .Sigmoid (),
        )
        cross_in =4 *c 
        self .local_mix =nn .Sequential (
        ConvBNAct (cross_in ,c ,kernel_size =1 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        ConvBNAct (
        c ,
        c ,
        kernel_size =3 ,
        groups =c ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        )
        self .branch_detail =ConvBNAct (
        c *2 ,
        c ,
        kernel_size =1 ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        )
        self .branch_stable =ConvBNAct (
        c *2 ,
        c ,
        kernel_size =1 ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        )
        self .residual_scale =nn .Parameter (torch .tensor (-3.0 ))

    def _coarse_guidance (self ,d ,s ):
        z =torch .cat ([d ,s ],dim =1 )
        b =z .size (0 )
        gap =F .adaptive_avg_pool2d (z ,1 ).flatten (1 )
        gmp =F .adaptive_max_pool2d (z ,1 ).flatten (1 )
        vec =torch .cat ([gap ,gmp ],dim =1 )
        return self .guidance_mlp (vec ).view (b ,self .channels ,1 ,1 )

    def forward (self ,detail ,stable ):
        g =self ._coarse_guidance (detail ,stable )
        cross =torch .cat (
        [detail ,stable ,detail *stable ,torch .abs (detail -stable )],
        dim =1 ,
        )
        fused =self .local_mix (cross )*(0.5 +0.5 *g )
        alpha =torch .sigmoid (self .residual_scale )
        d_delta =self .branch_detail (torch .cat ([detail ,fused ],dim =1 ))
        s_delta =self .branch_stable (torch .cat ([stable ,fused ],dim =1 ))
        return detail +alpha *d_delta ,stable +alpha *s_delta 


__all__ =["StitchBottleneckGuidedFusion"]
