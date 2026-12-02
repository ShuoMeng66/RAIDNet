"""MSIC — Multi-Scale Inspection Context（巡检多尺度上下文）.

论文主名用 MSIC，不要把 ASPP 当对外模块名。
实现上是轻量 atrous pyramid：接在各路 ConvBottleneck 之后，两路分家、不共享、不在此融合。

32×32×384 上 dilation 用 1 / 2 / 3（不要 DeepLab 的 12/18），可选 GAP 支。
每支 1×1 压通道，concat 后再 1×1 回到原通道。
残差：y = x + γ · aspp(x)，γ 初始为 0（关闭时与 Identity 前向等价）。
"""

from __future__ import annotations 

from typing import Iterable ,Optional ,Sequence ,Tuple ,Union 

import torch 
import torch .nn as nn 
import torch .nn .functional as F 


def _as_dilation_tuple (dilations :Union [Sequence [int ],int ])->Tuple [int ,...]:
    if isinstance (dilations ,int ):
        return (int (dilations ),)
    vals =tuple (int (d )for d in dilations )
    if not vals :
        raise ValueError ("MSIC dilations must be a non-empty sequence.")
    return vals 


class _SqueezeAtrousBranch (nn .Module ):
    """1×1 压通道 + 3×3 atrous（padding=dilation，空间尺寸不变）。"""

    def __init__ (self ,in_channels :int ,mid_channels :int ,dilation :int ):
        super ().__init__ ()
        dilation =max (1 ,int (dilation ))
        self .reduce =nn .Sequential (
        nn .Conv2d (in_channels ,mid_channels ,kernel_size =1 ,bias =False ),
        nn .BatchNorm2d (mid_channels ),
        nn .GELU (),
        )
        self .atrous =nn .Sequential (
        nn .Conv2d (
        mid_channels ,
        mid_channels ,
        kernel_size =3 ,
        padding =dilation ,
        dilation =dilation ,
        bias =False ,
        ),
        nn .BatchNorm2d (mid_channels ),
        nn .GELU (),
        )

    def forward (self ,x :torch .Tensor )->torch .Tensor :
        return self .atrous (self .reduce (x ))


class _GapBranch (nn .Module ):
    """图像级 GAP 支：池化 → 1×1 → 上采样回空间尺寸。"""

    def __init__ (self ,in_channels :int ,mid_channels :int ):
        super ().__init__ ()
        self .pool =nn .AdaptiveAvgPool2d (1 )
        self .proj =nn .Sequential (
        nn .Conv2d (in_channels ,mid_channels ,kernel_size =1 ,bias =False ),
        nn .BatchNorm2d (mid_channels ),
        nn .GELU (),
        )

    def forward (self ,x :torch .Tensor )->torch .Tensor :
        y =self .proj (self .pool (x ))
        return F .interpolate (y ,size =x .shape [-2 :],mode ="bilinear",align_corners =False )


class MultiScaleInspectionContext (nn .Module ):
    """Multi-Scale Inspection Context (MSIC).

    巡检编码器 bottleneck 上的多尺度上下文：轻量 atrous pyramid。
    两路 RGB / IR 必须各建一份，禁止共享权重，禁止在此做跨传感融合。
    """

    def __init__ (
    self ,
    channels :int ,
    mid_channels :Optional [int ]=None ,
    dilations :Union [Sequence [int ],int ]=(1 ,2 ,3 ),
    use_gap :bool =True ,
    gamma_init :float =0.0 ,
    ):
        super ().__init__ ()
        self .channels =int (channels )
        self .dilations =_as_dilation_tuple (dilations )
        self .use_gap =bool (use_gap )
        n_branches =len (self .dilations )+int (self .use_gap )
        if n_branches <1 :
            raise ValueError ("MSIC needs at least one branch.")
        if mid_channels is None :
            mid_channels =max (1 ,self .channels //n_branches )
        self .mid_channels =int (mid_channels )

        self .branches =nn .ModuleList (
        [
        _SqueezeAtrousBranch (self .channels ,self .mid_channels ,dilation =d )
        for d in self .dilations 
        ]
        )
        self .gap =_GapBranch (self .channels ,self .mid_channels )if self .use_gap else None 
        concat_channels =self .mid_channels *n_branches 
        # concat 后 1×1 回到 C；无激活，残差由 γ 缩放
        self .project =nn .Sequential (
        nn .Conv2d (concat_channels ,self .channels ,kernel_size =1 ,bias =False ),
        nn .BatchNorm2d (self .channels ),
        )
        self .gamma =nn .Parameter (torch .tensor (float (gamma_init )))

    def aspp (self ,x :torch .Tensor )->torch .Tensor :
        feats =[branch (x )for branch in self .branches ]
        if self .gap is not None :
            feats .append (self .gap (x ))
        return self .project (torch .cat (feats ,dim =1 ))

    def forward (self ,x :torch .Tensor )->torch .Tensor :
    # y = x + γ · aspp(x)；γ=0 时与输入逐元素相等
        return x +self .gamma *self .aspp (x )


def make_msic (
channels :int ,
mid_channels :Optional [int ]=None ,
dilations :Union [Iterable [int ],int ]=(1 ,2 ,3 ),
use_gap :bool =True ,
gamma_init :float =0.0 ,
)->MultiScaleInspectionContext :
    """Build one MSIC block. Call twice for the two streams (do not share)."""
    return MultiScaleInspectionContext (
    channels ,
    mid_channels =mid_channels ,
    dilations =dilations ,
    use_gap =use_gap ,
    gamma_init =gamma_init ,
    )


    # 论文 / 配置短名
MSIC =MultiScaleInspectionContext 

__all__ =[
"MultiScaleInspectionContext",
"MSIC",
"make_msic",
]
