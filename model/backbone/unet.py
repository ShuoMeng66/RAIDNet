"""6-channel U-Net trunk for an optional binary baseline comparison."""

from __future__ import annotations 

import torch 
import torch .nn as nn 
import torch .nn .functional as F 


class _DoubleConv (nn .Module ):
    def __init__ (self ,in_ch :int ,out_ch :int ):
        super ().__init__ ()
        self .net =nn .Sequential (
        nn .Conv2d (in_ch ,out_ch ,3 ,padding =1 ,bias =False ),
        nn .BatchNorm2d (out_ch ),
        nn .ReLU (inplace =True ),
        nn .Conv2d (out_ch ,out_ch ,3 ,padding =1 ,bias =False ),
        nn .BatchNorm2d (out_ch ),
        nn .ReLU (inplace =True ),
        )

    def forward (self ,x :torch .Tensor )->torch .Tensor :
        return self .net (x )


class DualModalUNet (nn .Module ):
    """Concatenated RGB+IR U-Net. Input ``(B,6,H,W)``, logits ``(B,1,H,W)``."""

    def __init__ (self ,in_channels :int =6 ,base_channels :int =64 ,num_classes :int =1 ):
        super ().__init__ ()
        c1 ,c2 ,c3 ,c4 ,c5 =(
        base_channels ,
        base_channels *2 ,
        base_channels *4 ,
        base_channels *8 ,
        base_channels *16 ,
        )
        self .enc1 =_DoubleConv (in_channels ,c1 )
        self .enc2 =_DoubleConv (c1 ,c2 )
        self .enc3 =_DoubleConv (c2 ,c3 )
        self .enc4 =_DoubleConv (c3 ,c4 )
        self .pool =nn .MaxPool2d (2 )
        self .bottleneck =_DoubleConv (c4 ,c5 )
        self .up4 =nn .ConvTranspose2d (c5 ,c4 ,2 ,stride =2 )
        self .dec4 =_DoubleConv (c5 ,c4 )
        self .up3 =nn .ConvTranspose2d (c4 ,c3 ,2 ,stride =2 )
        self .dec3 =_DoubleConv (c4 ,c3 )
        self .up2 =nn .ConvTranspose2d (c3 ,c2 ,2 ,stride =2 )
        self .dec2 =_DoubleConv (c3 ,c2 )
        self .up1 =nn .ConvTranspose2d (c2 ,c1 ,2 ,stride =2 )
        self .dec1 =_DoubleConv (c2 ,c1 )
        self .head =nn .Conv2d (c1 ,num_classes ,1 )

    def forward (self ,x :torch .Tensor ,return_aux :bool =False ):
        e1 =self .enc1 (x )
        e2 =self .enc2 (self .pool (e1 ))
        e3 =self .enc3 (self .pool (e2 ))
        e4 =self .enc4 (self .pool (e3 ))
        b =self .bottleneck (self .pool (e4 ))
        d4 =self .dec4 (torch .cat ([self .up4 (b ),e4 ],dim =1 ))
        d3 =self .dec3 (torch .cat ([self .up3 (d4 ),e3 ],dim =1 ))
        d2 =self .dec2 (torch .cat ([self .up2 (d3 ),e2 ],dim =1 ))
        d1 =self .dec1 (torch .cat ([self .up1 (d2 ),e1 ],dim =1 ))
        logits =self .head (d1 )
        if logits .shape [-2 :]!=x .shape [-2 :]:
            logits =F .interpolate (logits ,size =x .shape [-2 :],mode ="bilinear",align_corners =False )
        if return_aux :
            return logits ,{}
        return logits 


def make_unet (cfg :dict |None =None )->DualModalUNet :
    cfg =cfg or {}
    return DualModalUNet (
    in_channels =int (cfg .get ("in_channels",6 )),
    base_channels =int (cfg .get ("base_channels",64 )),
    num_classes =int (cfg .get ("num_classes",1 )),
    )
