"""形态学更新模块"""
import torch 
import torch .nn as nn 
from model .backbone .dis .base import make_update_norm 


class ShapePreservingUpdate (nn .Module ):
    """形状感知的更新仲裁模块，保留传入的 ERA 更新

    Args:
        channels: 通道数
        ratio: 通道缩减比例，默认8
        min_channels: 最小中间通道数，默认8
        kernel_size: 卷积核大小，默认5
        residual_init: 残差缩放初始值，默认-3.0
        scale_cap: 缩放上限，默认0.25
        gate_init: 门控初始值，默认0.0
        norm_type: 归一化类型，默认"group"
        rms_guard: 是否使用RMS保护，默认True
        rms_min: RMS最小值，默认0.5
        rms_max: RMS最大值，默认1.5
        eps: 数值稳定性常数，默认1e-6
    """

    def __init__ (
    self ,
    channels ,
    ratio =8 ,
    min_channels =8 ,
    kernel_size =5 ,
    residual_init =-3.0 ,
    scale_cap =0.25 ,
    gate_init =0.0 ,
    norm_type ="group",
    rms_guard =True ,
    rms_min =0.5 ,
    rms_max =1.5 ,
    eps =1e-6 ,
    ):
        super ().__init__ ()
        channels =max (1 ,int (channels ))
        ratio =max (1 ,int (ratio ))
        min_channels =max (1 ,int (min_channels ))
        kernel_size =max (3 ,int (kernel_size ))
        if kernel_size %2 ==0 :
            kernel_size +=1 
        mid_channels =max (1 ,max (min_channels ,channels //ratio ))
        padding =kernel_size //2 

        self .scale_cap =float (scale_cap )
        self .rms_guard =bool (rms_guard )
        self .rms_min =float (rms_min )
        self .rms_max =float (rms_max )
        self .eps =float (eps )

        self .reduce =nn .Sequential (
        nn .Conv2d (channels ,mid_channels ,1 ,bias =False ),
        make_update_norm (norm_type ,mid_channels ),
        nn .GELU (),
        )
        self .local_square =nn .Conv2d (
        mid_channels ,
        mid_channels ,
        kernel_size ,
        padding =padding ,
        groups =mid_channels ,
        bias =False ,
        )
        self .local_horizontal =nn .Conv2d (
        mid_channels ,
        mid_channels ,
        (1 ,kernel_size ),
        padding =(0 ,padding ),
        groups =mid_channels ,
        bias =False ,
        )
        self .local_vertical =nn .Conv2d (
        mid_channels ,
        mid_channels ,
        (kernel_size ,1 ),
        padding =(padding ,0 ),
        groups =mid_channels ,
        bias =False ,
        )
        self .local_fuse =nn .Sequential (
        nn .Conv2d (mid_channels *3 ,mid_channels ,1 ,bias =False ),
        make_update_norm (norm_type ,mid_channels ),
        nn .GELU (),
        )
        self .delta_project =nn .Conv2d (mid_channels ,channels ,1 ,bias =True )
        self .arbitration =nn .Sequential (
        nn .Conv2d (channels *4 ,mid_channels ,1 ,bias =False ),
        make_update_norm (norm_type ,mid_channels ),
        nn .GELU (),
        nn .Conv2d (mid_channels ,1 ,1 ,bias =True ),
        )
        self .residual_scale =nn .Parameter (torch .tensor (float (residual_init )))
        self .last_mix_rate =None 
        self .last_update_scale =None 

        nn .init .zeros_ (self .delta_project .weight )
        nn .init .zeros_ (self .delta_project .bias )
        nn .init .zeros_ (self .arbitration [-1 ].weight )
        nn .init .constant_ (self .arbitration [-1 ].bias ,float (gate_init ))

    def energy_guard (self ,base ,refined ):
        """能量保护，防止更新过度改变特征的能量"""
        if not self .rms_guard :
            return refined 
        base_rms =base .pow (2 ).mean (dim =(2 ,3 ),keepdim =True ).add (self .eps ).sqrt ()
        refined_rms =refined .pow (2 ).mean (dim =(2 ,3 ),keepdim =True ).add (self .eps ).sqrt ()
        ratio =(base_rms /refined_rms ).clamp (self .rms_min ,self .rms_max ).detach ()
        return refined *ratio 

    def forward (self ,x ):
        base =x 
        reduced =self .reduce (base )
        local =torch .cat (
        [
        self .local_square (reduced ),
        self .local_horizontal (reduced ),
        self .local_vertical (reduced ),
        ],
        dim =1 ,
        )
        shape =base +self .delta_project (self .local_fuse (local ))
        delta =shape -base 
        arb_input =torch .cat ([base ,shape ,delta .abs (),base *shape ],dim =1 )
        mix =torch .sigmoid (self .arbitration (arb_input ))
        update_scale =self .scale_cap *torch .sigmoid (self .residual_scale )
        refined =base +update_scale *mix *delta 
        refined =self .energy_guard (base ,refined )
        self .last_mix_rate =mix .detach ().mean ()
        self .last_update_scale =update_scale .detach ()
        return refined 
