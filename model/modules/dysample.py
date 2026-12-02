"""DySample - 动态上采样模块"""
import math 
import torch 
import torch .nn as nn 
import torch .nn .functional as F 


class DynamicSample (nn .Module ):
    """动态上采样模块

    Args:
        channels: 通道数
        scale: 上采样倍数，默认2
        groups: 分组数，默认4
        offset_kernel: 偏移卷积核大小，默认1
    """

    def __init__ (self ,channels ,scale =2 ,groups =4 ,offset_kernel =1 ):
        super ().__init__ ()
        groups =max (1 ,min (int (groups ),int (channels )))
        if channels %groups !=0 :
            groups =math .gcd (int (channels ),groups )or 1 
        self .scale =scale 
        self .groups =groups 
        self .offset =nn .Conv2d (
        channels ,
        2 *groups *(scale **2 ),
        kernel_size =offset_kernel ,
        padding =offset_kernel //2 ,
        bias =True ,
        )
        self .pre =nn .Sequential (
        nn .Conv2d (channels ,channels ,kernel_size =1 ,bias =False ),
        nn .BatchNorm2d (channels ),
        nn .GELU (),
        )
        nn .init .zeros_ (self .offset .weight )
        nn .init .zeros_ (self .offset .bias )

    def forward (self ,x ):
        b ,c ,h ,w =x .shape 
        groups =self .groups 
        scale =self .scale 
        channels_per_group =c //groups 

        feat =self .pre (x )
        offsets =self .offset (feat ).view (b ,groups ,2 ,scale *scale ,h ,w )
        feat_grouped =feat .view (b ,groups ,channels_per_group ,h ,w )

        yy ,xx =torch .meshgrid (
        torch .arange (h ,device =x .device ,dtype =x .dtype ),
        torch .arange (w ,device =x .device ,dtype =x .dtype ),
        indexing ="ij",
        )
        sub_y =(torch .arange (scale ,device =x .device ,dtype =x .dtype )+0.5 )/scale -0.5 
        sub_x =(torch .arange (scale ,device =x .device ,dtype =x .dtype )+0.5 )/scale -0.5 
        rel_y ,rel_x =torch .meshgrid (sub_y ,sub_x ,indexing ="ij")
        rel =torch .stack ([rel_x .reshape (-1 ),rel_y .reshape (-1 )],dim =0 )

        base =torch .stack ([xx ,yy ],dim =0 ).view (1 ,1 ,2 ,1 ,h ,w )
        rel =rel .view (1 ,1 ,2 ,scale *scale ,1 ,1 )
        coords =base +rel +offsets 
        coords =coords .permute (0 ,1 ,4 ,5 ,3 ,2 ).contiguous ().view (b ,groups ,h ,w ,scale ,scale ,2 )
        coords =coords .permute (0 ,1 ,2 ,4 ,3 ,5 ,6 ).contiguous ().view (
        b ,groups ,h *scale ,w *scale ,2 
        )

        grid_x =2.0 *coords [...,0 ]/max (w -1 ,1 )-1.0 
        grid_y =2.0 *coords [...,1 ]/max (h -1 ,1 )-1.0 
        grid =torch .stack ([grid_x ,grid_y ],dim =-1 )

        outputs =[]
        for group_idx in range (groups ):
            outputs .append (
            F .grid_sample (
            feat_grouped [:,group_idx ],
            grid [:,group_idx ],
            mode ="bilinear",
            padding_mode ="border",
            align_corners =True ,
            )
            )
        return torch .cat (outputs ,dim =1 )


        # 别名
DySample =DynamicSample 
