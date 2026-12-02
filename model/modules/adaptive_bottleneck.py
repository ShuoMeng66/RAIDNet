"""Adaptive modality bottleneck module."""

import torch 
import torch .nn as nn 

from model .base import ConvBNAct 
from model .modules .boundary import CrackContourPriorGate 


class ChannelGate (nn .Module ):
    def __init__ (self ,channels ,reduction =16 ):
        super ().__init__ ()
        self .avg_pool =nn .AdaptiveAvgPool2d (1 )
        self .max_pool =nn .AdaptiveMaxPool2d (1 )
        mid_channels =max (channels //reduction ,8 )
        self .fc =nn .Sequential (
        nn .Linear (channels ,mid_channels ,bias =False ),
        nn .GELU (),
        nn .Linear (mid_channels ,channels ,bias =False ),
        nn .Sigmoid (),
        )

    def forward (self ,x ):
        b ,c ,_ ,_ =x .size ()
        avg_out =self .fc (self .avg_pool (x ).view (b ,c ))
        max_out =self .fc (self .max_pool (x ).view (b ,c ))
        return (0.5 *(avg_out +max_out )).view (b ,c ,1 ,1 )


class SpatialGate (nn .Module ):
    def __init__ (self ,kernel_size =7 ):
        super ().__init__ ()
        self .conv =nn .Sequential (
        nn .Conv2d (2 ,1 ,kernel_size ,padding =kernel_size //2 ,bias =False ),
        nn .BatchNorm2d (1 ),
        nn .Sigmoid (),
        )

    def forward (self ,x ):
        avg_out =torch .mean (x ,dim =1 ,keepdim =True )
        max_out ,_ =torch .max (x ,dim =1 ,keepdim =True )
        return self .conv (torch .cat ([avg_out ,max_out ],dim =1 ))


class DirectionalAggregation (nn .Module ):
    def __init__ (self ,channels ,use_reparam =False ,deploy_reparam =False ):
        super ().__init__ ()
        self .horizontal =nn .Sequential (
        nn .Conv2d (
        channels ,
        channels ,
        kernel_size =(1 ,7 ),
        padding =(0 ,3 ),
        groups =channels ,
        bias =False ,
        ),
        nn .BatchNorm2d (channels ),
        nn .GELU (),
        )
        self .vertical =nn .Sequential (
        nn .Conv2d (
        channels ,
        channels ,
        kernel_size =(7 ,1 ),
        padding =(3 ,0 ),
        groups =channels ,
        bias =False ,
        ),
        nn .BatchNorm2d (channels ),
        nn .GELU (),
        )
        self .diagonal1 =ConvBNAct (
        channels ,
        channels ,
        kernel_size =7 ,
        groups =channels ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        )
        self .diagonal2 =ConvBNAct (
        channels ,
        channels ,
        kernel_size =7 ,
        groups =channels ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        )
        self .fusion =nn .Sequential (
        ConvBNAct (
        channels *4 ,
        channels ,
        kernel_size =1 ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        ConvBNAct (
        channels ,
        channels ,
        kernel_size =3 ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        )
        self .scale =nn .Parameter (torch .tensor (0.5 ))

    def forward (self ,x ):
        fused =self .fusion (
        torch .cat (
        [
        self .horizontal (x ),
        self .vertical (x ),
        self .diagonal1 (x ),
        self .diagonal2 (x ),
        ],
        dim =1 ,
        )
        )
        return x +torch .sigmoid (self .scale )*fused 


class ModalityWeightNet (nn .Module ):
    def __init__ (self ,channels ):
        super ().__init__ ()
        hidden_channels =max (channels //4 ,1 )
        self .weight_net =nn .Sequential (
        nn .AdaptiveAvgPool2d (1 ),
        nn .Conv2d (channels *2 ,hidden_channels ,1 ),
        nn .GELU (),
        nn .Conv2d (hidden_channels ,2 ,1 ),
        nn .Softmax (dim =1 ),
        )

    def forward (self ,detail_feat ,stable_feat ):
        weights =self .weight_net (torch .cat ([detail_feat ,stable_feat ],dim =1 ))
        return weights [:,0 :1 ,:,:],weights [:,1 :2 ,:,:]


class AdaptiveModalityBottleneck (nn .Module ):
    def __init__ (
    self ,
    in_channels ,
    out_channels ,
    reduction =16 ,
    use_channel_gate =True ,
    use_spatial_gate =True ,
    use_directional =True ,
    use_contour_prior =False ,
    contour_prior_hidden_channels =None ,
    contour_prior_scale_init =-3.0 ,
    use_reparam =False ,
    deploy_reparam =False ,
    ):
        super ().__init__ ()
        self .use_channel_gate =use_channel_gate 
        self .use_spatial_gate =use_spatial_gate 
        self .use_directional =use_directional 
        self .use_contour_prior =use_contour_prior 
        self .last_contour_prior =None 
        self .detail_in_proj =ConvBNAct (in_channels ,out_channels ,kernel_size =1 )
        self .stable_in_proj =ConvBNAct (in_channels ,out_channels ,kernel_size =1 )
        self .detail_block =nn .Sequential (
        ConvBNAct (
        out_channels ,
        out_channels ,
        kernel_size =3 ,
        groups =out_channels ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        ConvBNAct (
        out_channels ,
        out_channels ,
        kernel_size =3 ,
        groups =out_channels ,
        act =False ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        )
        self .stable_block =nn .Sequential (
        ConvBNAct (
        out_channels ,
        out_channels ,
        kernel_size =3 ,
        groups =out_channels ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        ConvBNAct (
        out_channels ,
        out_channels ,
        kernel_size =3 ,
        groups =out_channels ,
        act =False ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        )
        self .act =nn .GELU ()
        if use_channel_gate :
            self .channel_gate =ChannelGate (out_channels ,reduction )
        if use_spatial_gate :
            self .spatial_gate =SpatialGate (kernel_size =7 )
        self .modality_weight_net =ModalityWeightNet (out_channels )
        if use_directional :
            self .directional =DirectionalAggregation (
            out_channels ,
            use_reparam =use_reparam ,
            deploy_reparam =deploy_reparam ,
            )
        if use_contour_prior :
            self .contour_prior =CrackContourPriorGate (
            out_channels ,
            hidden_channels =contour_prior_hidden_channels ,
            scale_init =contour_prior_scale_init ,
            use_reparam =use_reparam ,
            deploy_reparam =deploy_reparam ,
            )

    def forward (self ,detail_feat ,stable_feat ,detail_source =None ,stable_source =None ):
        self .last_contour_prior =None 
        detail_proj =self .detail_in_proj (detail_feat )
        stable_proj =self .stable_in_proj (stable_feat )
        detail_x =self .act (self .detail_block (detail_proj )+detail_proj )
        stable_x =self .act (self .stable_block (stable_proj )+stable_proj )

        if self .use_channel_gate :
            detail_x =detail_x *self .channel_gate (detail_x )
            stable_x =stable_x *self .channel_gate (stable_x )
        if self .use_spatial_gate :
            detail_x =detail_x *self .spatial_gate (detail_x )
            stable_x =stable_x *self .spatial_gate (stable_x )

        detail_weight ,stable_weight =self .modality_weight_net (detail_x ,stable_x )
        detail_enhanced =detail_x *detail_weight +stable_x *stable_weight *0.1 
        stable_enhanced =stable_x *stable_weight +detail_x *detail_weight *0.1 
        if self .use_directional :
            detail_enhanced =self .directional (detail_enhanced )
            stable_enhanced =self .directional (stable_enhanced )
        if self .use_contour_prior :
            detail_enhanced ,stable_enhanced ,self .last_contour_prior =self .contour_prior (
            detail_enhanced ,
            stable_enhanced ,
            detail_source =detail_source ,
            stable_source =stable_source ,
            )
        return detail_enhanced ,stable_enhanced 


__all__ =[
"ChannelGate",
"SpatialGate",
"DirectionalAggregation",
"ModalityWeightNet",
"AdaptiveModalityBottleneck",
]
