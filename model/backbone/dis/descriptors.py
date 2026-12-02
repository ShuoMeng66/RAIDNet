"""描述符模块 - 用于特征描述和门控"""
import math 
import torch 
import torch .nn as nn 
import torch .nn .functional as F 
from model .backbone .dis .base import ConvBNAct 


class SpectralCueDescriptor (nn .Module ):
    """空间频率门控描述符

    轻量级的坐标+低频线索，用于可靠性门控。

    Args:
        out_channels: 输出通道数，默认4
        freq_size: 频率大小，默认8
    """

    def __init__ (self ,out_channels =4 ,freq_size =8 ):
        super ().__init__ ()
        self .out_channels =out_channels 
        self .freq_size =freq_size 
        self .proj =nn .Sequential (
        nn .Conv2d (6 ,out_channels ,kernel_size =1 ,bias =False ),
        nn .BatchNorm2d (out_channels ),
        nn .GELU (),
        )

    @staticmethod 
    def dct_basis (size ,u ,v ,device ,dtype ):
        """计算DCT基函数"""
        idx =torch .arange (size ,device =device ,dtype =dtype )
        yy ,xx =torch .meshgrid (idx ,idx ,indexing ="ij")
        basis_y =torch .cos (math .pi *(yy +0.5 )*u /size )
        basis_x =torch .cos (math .pi *(xx +0.5 )*v /size )
        return basis_y *basis_x 

    def low_frequency_maps (self ,x ,h ,w ):
        """提取低频特征图"""
        size =min (self .freq_size ,h ,w )
        pooled =F .adaptive_avg_pool2d (x ,(size ,size ))
        coeffs =[]
        for u ,v in [(0 ,0 ),(0 ,1 ),(1 ,0 ),(1 ,1 )]:
            basis =self .dct_basis (size ,u ,v ,x .device ,x .dtype ).view (1 ,1 ,size ,size )
            coeff =(pooled *basis ).mean (dim =(2 ,3 ),keepdim =True )
            coeffs .append (coeff .expand (-1 ,-1 ,h ,w ))
        return coeffs 

    def forward (self ,source ,target ):
        diff =(source -target ).abs ()
        cue =torch .cat ([source ,target ,diff ],dim =1 ).mean (dim =1 ,keepdim =True )
        h ,w =cue .shape [-2 :]
        coord_h =cue .mean (dim =3 ,keepdim =True ).expand (-1 ,-1 ,h ,w )
        coord_w =cue .mean (dim =2 ,keepdim =True ).expand (-1 ,-1 ,h ,w )
        freq_maps =self .low_frequency_maps (cue ,h ,w )
        return self .proj (torch .cat ([coord_h ,coord_w ]+freq_maps ,dim =1 ))


class GradientDirectionPrior (nn .Module ):
    """梯度方向先验

    基于 Sobel 的轻量级方向先验，用于 SeamWeave 方向逻辑。

    Args:
        cell_size: 单元格大小，默认7
        hidden_channels: 隐藏通道数，默认8
        scale_init: 缩放初始值，默认-2.0
        eps: 数值稳定性常数，默认1e-6
    """

    def __init__ (self ,cell_size =7 ,hidden_channels =8 ,scale_init =-2.0 ,eps =1e-6 ):
        super ().__init__ ()
        self .cell_size =int (cell_size )
        self .eps =float (eps )
        self .proj =nn .Sequential (
        ConvBNAct (4 ,hidden_channels ,1 ),
        nn .Conv2d (hidden_channels ,4 ,1 ),
        )
        nn .init .zeros_ (self .proj [-1 ].weight )
        nn .init .zeros_ (self .proj [-1 ].bias )
        self .scale =nn .Parameter (torch .tensor (float (scale_init )))
        sobel_x =torch .tensor (
        [[[-1.0 ,0.0 ,1.0 ],[-2.0 ,0.0 ,2.0 ],[-1.0 ,0.0 ,1.0 ]]],
        dtype =torch .float32 ,
        ).unsqueeze (0 )
        sobel_y =torch .tensor (
        [[[-1.0 ,-2.0 ,-1.0 ],[0.0 ,0.0 ,0.0 ],[1.0 ,2.0 ,1.0 ]]],
        dtype =torch .float32 ,
        ).unsqueeze (0 )
        self .register_buffer ("sobel_x",sobel_x )
        self .register_buffer ("sobel_y",sobel_y )

    def forward (self ,x ):
        gray =x .mean (dim =1 ,keepdim =True )
        gx =F .conv2d (gray ,self .sobel_x .to (dtype =gray .dtype ),padding =1 )
        gy =F .conv2d (gray ,self .sobel_y .to (dtype =gray .dtype ),padding =1 )

        r_h =gy .abs ()
        r_v =gx .abs ()
        r_d1 =(gx -gy ).abs ()*0.70710678 
        r_d2 =(gx +gy ).abs ()*0.70710678 
        resp =torch .cat ([r_h ,r_v ,r_d1 ,r_d2 ],dim =1 )

        kernel =max (1 ,int (self .cell_size ))
        if kernel %2 ==0 :
            kernel +=1 
        if kernel >1 :
            resp =F .avg_pool2d (resp ,kernel_size =kernel ,stride =1 ,padding =kernel //2 )

        resp =resp /resp .detach ().mean (dim =(2 ,3 ),keepdim =True ).clamp_min (self .eps )
        resp =resp .clamp (0.0 ,5.0 )
        return torch .sigmoid (self .scale )*self .proj (resp )


class ArtifactSuppressGate (nn .Module ):
    """接缝抑制门控

    抑制长直砌体接缝，同时保留不规则的裂缝响应。

    Args:
        channels: 通道数
        strip_size: 条带大小，默认9
    """

    def __init__ (self ,channels ,strip_size =9 ):
        super ().__init__ ()
        self .strip_size =strip_size 
        self .gate =nn .Sequential (
        nn .Conv2d (4 ,channels ,kernel_size =1 ,bias =False ),
        nn .BatchNorm2d (channels ),
        nn .GELU (),
        nn .Conv2d (channels ,1 ,kernel_size =1 ),
        nn .Sigmoid (),
        )

    def forward (self ,x ):
        edge =(x -F .avg_pool2d (x ,kernel_size =3 ,stride =1 ,padding =1 )).abs ().mean (dim =1 ,keepdim =True )
        h_line =F .avg_pool2d (edge ,kernel_size =(1 ,self .strip_size ),stride =1 ,padding =(0 ,self .strip_size //2 ))
        v_line =F .avg_pool2d (edge ,kernel_size =(self .strip_size ,1 ),stride =1 ,padding =(self .strip_size //2 ,0 ))
        straight =torch .maximum (h_line ,v_line )
        irregular =(edge -straight ).abs ()
        seam_prob =self .gate (torch .cat ([edge ,h_line ,v_line ,irregular ],dim =1 ))
        return x *(1.0 -0.5 *seam_prob )
