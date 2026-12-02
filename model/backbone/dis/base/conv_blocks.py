"""基础卷积模块

包含项目中使用的基础卷积、批归一化和激活函数组合。
"""
from typing import Union ,Tuple 
import torch 
import torch .nn as nn 
import torch .nn .functional as F 


class ACRepConvBNAct (nn .Module ):
    """ACNet风格的重参数化卷积模块

    在训练时使用3x3 + 1x3 + 3x1三个分支，在部署时融合为单个3x3卷积。
    这种设计可以在不增加推理成本的情况下提升训练时的表达能力。

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        groups: 分组卷积的组数，默认为1
        act: 是否使用激活函数，默认为True
        deploy: 是否为部署模式，默认为False

    Examples:
        >>> # 训练模式
        >>> conv = ACRepConvBNAct(64, 64, deploy=False)
        >>> x = torch.randn(2, 64, 32, 32)
        >>> y = conv(x)
        >>>
        >>> # 切换到部署模式
        >>> conv.switch_to_deploy()
        >>> y_deploy = conv(x)
    """

    def __init__ (
    self ,
    in_channels :int ,
    out_channels :int ,
    groups :int =1 ,
    act :bool =True ,
    deploy :bool =False 
    ):
        super ().__init__ ()
        self .deploy =deploy 
        self .groups =groups 
        self .act =nn .GELU ()if act else nn .Identity ()

        if deploy :
            self .reparam =nn .Conv2d (
            in_channels ,
            out_channels ,
            kernel_size =3 ,
            padding =1 ,
            groups =groups ,
            bias =True ,
            )
        else :
            self .branch_3x3 =self .make_branch (in_channels ,out_channels ,3 ,1 ,groups )
            self .branch_1x3 =self .make_branch (in_channels ,out_channels ,(1 ,3 ),(0 ,1 ),groups )
            self .branch_3x1 =self .make_branch (in_channels ,out_channels ,(3 ,1 ),(1 ,0 ),groups )

    @staticmethod 
    def make_branch (
    in_channels :int ,
    out_channels :int ,
    kernel_size :Union [int ,Tuple [int ,int ]],
    padding :Union [int ,Tuple [int ,int ]],
    groups :int 
    )->nn .Sequential :
        """创建一个卷积-BN分支"""
        return nn .Sequential (
        nn .Conv2d (
        in_channels ,
        out_channels ,
        kernel_size =kernel_size ,
        padding =padding ,
        groups =groups ,
        bias =False ,
        ),
        nn .BatchNorm2d (out_channels ),
        )

    @staticmethod 
    def fuse_conv_bn (branch :nn .Sequential )->Tuple [torch .Tensor ,torch .Tensor ]:
        """融合卷积和批归一化层

        将Conv2d和BatchNorm2d融合为等效的单个Conv2d层。

        Args:
            branch: 包含Conv2d和BatchNorm2d的Sequential模块

        Returns:
            融合后的权重和偏置
        """
        conv =branch [0 ]
        bn =branch [1 ]
        weight =conv .weight 
        bias =torch .zeros (weight .shape [0 ],device =weight .device ,dtype =weight .dtype )
        std =torch .sqrt (bn .running_var +bn .eps )
        scale =(bn .weight /std ).reshape (-1 ,1 ,1 ,1 )
        fused_weight =weight *scale 
        fused_bias =bn .bias +(bias -bn .running_mean )*bn .weight /std 
        return fused_weight ,fused_bias 

    @staticmethod 
    def pad_to_3x3 (kernel :torch .Tensor )->torch .Tensor :
        """将任意大小的卷积核填充到3x3

        Args:
            kernel: 输入卷积核张量

        Returns:
            填充后的3x3卷积核
        """
        if kernel .shape [-2 :]==(3 ,3 ):
            return kernel 
        pad_h =3 -kernel .shape [-2 ]
        pad_w =3 -kernel .shape [-1 ]
        top =pad_h //2 
        bottom =pad_h -top 
        left =pad_w //2 
        right =pad_w -left 
        return F .pad (kernel ,[left ,right ,top ,bottom ])

    def get_equivalent_kernel_bias (self )->Tuple [torch .Tensor ,torch .Tensor ]:
        """获取等效的融合卷积核和偏置

        将三个分支融合为单个等效的3x3卷积。

        Returns:
            融合后的卷积核和偏置
        """
        kernel_3x3 ,bias_3x3 =self .fuse_conv_bn (self .branch_3x3 )
        kernel_1x3 ,bias_1x3 =self .fuse_conv_bn (self .branch_1x3 )
        kernel_3x1 ,bias_3x1 =self .fuse_conv_bn (self .branch_3x1 )
        kernel =kernel_3x3 +self .pad_to_3x3 (kernel_1x3 )+self .pad_to_3x3 (kernel_3x1 )
        bias =bias_3x3 +bias_1x3 +bias_3x1 
        return kernel ,bias 

    def switch_to_deploy (self )->None :
        """切换到部署模式

        将三分支结构融合为单个卷积层，减少推理时的计算开销。
        """
        if self .deploy :
            return 
        kernel ,bias =self .get_equivalent_kernel_bias ()
        conv =self .branch_3x3 [0 ]
        self .reparam =nn .Conv2d (
        conv .in_channels ,
        conv .out_channels ,
        kernel_size =3 ,
        padding =1 ,
        groups =self .groups ,
        bias =True ,
        )
        self .reparam .weight .data .copy_ (kernel )
        self .reparam .bias .data .copy_ (bias )
        del self .branch_3x3 
        del self .branch_1x3 
        del self .branch_3x1 
        self .deploy =True 

    def forward (self ,x :torch .Tensor )->torch .Tensor :
        """前向传播

        Args:
            x: 输入张量，形状为(B, C, H, W)

        Returns:
            输出张量，形状为(B, C', H, W)
        """
        if self .deploy :
            return self .act (self .reparam (x ))
        out =self .branch_3x3 (x )+self .branch_1x3 (x )+self .branch_3x1 (x )
        return self .act (out )


class ConvBNAct (nn .Module ):
    """标准卷积-BN-激活模块

    封装了常用的Conv2d-BatchNorm2d-Activation组合。
    支持可选的重参数化（使用ACRepConvBNAct）。

    Args:
        in_channels: 输入通道数
        out_channels: 输出通道数
        kernel_size: 卷积核大小，默认为3
        groups: 分组卷积的组数，默认为1
        act: 是否使用激活函数，默认为True
        use_reparam: 是否使用重参数化，默认为False
        deploy: 是否为部署模式，默认为False

    Examples:
        >>> # 标准卷积
        >>> conv = ConvBNAct(3, 64, kernel_size=3)
        >>> x = torch.randn(2, 3, 224, 224)
        >>> y = conv(x)
        >>>
        >>> # 使用重参数化
        >>> conv_reparam = ConvBNAct(64, 64, use_reparam=True)
    """

    def __init__ (
    self ,
    in_channels :int ,
    out_channels :int ,
    kernel_size :int =3 ,
    groups :int =1 ,
    act :bool =True ,
    use_reparam :bool =False ,
    deploy :bool =False ,
    ):
        super ().__init__ ()
        if use_reparam and kernel_size ==3 :
            self .block =ACRepConvBNAct (
            in_channels ,out_channels ,groups =groups ,act =act ,deploy =deploy 
            )
            return 
        padding =kernel_size //2 
        layers =[
        nn .Conv2d (in_channels ,out_channels ,kernel_size ,padding =padding ,groups =groups ,bias =False ),
        nn .BatchNorm2d (out_channels ),
        ]
        if act :
            layers .append (nn .GELU ())
        self .block =nn .Sequential (*layers )

    def forward (self ,x :torch .Tensor )->torch .Tensor :
        """前向传播

        Args:
            x: 输入张量，形状为(B, C, H, W)

        Returns:
            输出张量，形状为(B, C', H, W)
        """
        return self .block (x )


def make_update_norm (norm_type :str ,channels :int )->nn .Module :
    """创建归一化层

    根据指定的类型创建相应的归一化层。支持BatchNorm、InstanceNorm、GroupNorm等。

    Args:
        norm_type: 归一化类型，可选值：
            - "none" 或 "identity": 不使用归一化
            - "batch" 或 "bn": BatchNorm2d
            - "instance" 或 "in": InstanceNorm2d
            - "group" (默认): GroupNorm
        channels: 通道数

    Returns:
        归一化层模块

    Examples:
        >>> norm = make_update_norm("batch", 64)
        >>> x = torch.randn(2, 64, 32, 32)
        >>> y = norm(x)
    """
    norm_type =str (norm_type or "group").lower ()
    channels =max (1 ,int (channels ))

    if norm_type in {"none","identity"}:
        return nn .Identity ()
    if norm_type in {"batch","bn"}:
        return nn .BatchNorm2d (channels )
    if norm_type in {"instance","in"}:
        return nn .InstanceNorm2d (channels ,affine =True )

        # GroupNorm - 自动选择合适的组数
    groups =min (8 ,channels )
    while groups >1 and channels %groups !=0 :
        groups -=1 
    return nn .GroupNorm (groups ,channels )
