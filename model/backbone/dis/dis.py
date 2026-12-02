import math 

import torch 
import torch .nn as nn 
import torch .nn .functional as F 

# 导入重构后的基础模块（保持向后兼容）
from model .base import ACRepConvBNAct ,ConvBNAct ,make_update_norm 

# 导入重构后的特异性模块（保持向后兼容）
from model .modules import (
FiTConv2d ,
DynamicSample ,
DySample ,
EvidencePreservingMorphologyUpdate ,
SpatialFrequencyGateDescriptor ,
GradientDirectionPrior ,
SeamSuppressionGate ,
TopologyEvidence ,
TopologyDirectionPrior ,
AdaptiveModalityBottleneck ,
CrackContourPriorGate ,
StitchBottleneckGuidedFusion ,
)

# 为了向后兼容，在此文件中也保留这些类的引用
# 这样旧代码仍然可以从 model.model 导入
__all__ =[
'ACRepConvBNAct','ConvBNAct','make_update_norm',
'FiTConv2d','DynamicSample','DySample',
'EvidencePreservingMorphologyUpdate',
'SpatialFrequencyGateDescriptor','GradientDirectionPrior','SeamSuppressionGate',
'TopologyEvidence','TopologyDirectionPrior','CrackContourPriorGate',
]


# ============================================================================
# 以下类已迁移到相应模块，此处保留注释供参考
# ============================================================================
# model/base/conv_blocks.py:
#   - ACRepConvBNAct, ConvBNAct, make_update_norm
# model/modules/fitconv.py:
#   - FiTConv2d
# model/modules/dysample.py:
#   - DynamicSample, DySample
# model/modules/morphology.py:
#   - EvidencePreservingMorphologyUpdate
# model/modules/descriptors.py:
#   - SpatialFrequencyGateDescriptor, GradientDirectionPrior, SeamSuppressionGate
# model/modules/topology.py:
#   - TopologyEvidence, TopologyDirectionPrior
# ============================================================================



class RGBDetailFiTConvBlock (nn .Module ):
    """RGB-specific FiTConv block with difference cues and optional seam suppression."""

    def __init__ (
    self ,
    in_channels ,
    out_channels ,
    fit_conv_points =5 ,
    use_seam_suppression =False ,
    use_prior_fit_conv =False ,
    use_topo_fit_conv =False ,
    deg_weight =0.75 ,
    topo_fit_weight =0.35 ,
    prior_cell_size =7 ,
    prior_hidden_channels =8 ,
    use_consistency_guided =False ,
    use_reparam =False ,
    deploy_reparam =False ,
    ):
        super ().__init__ ()
        self .deg_weight =float (deg_weight )
        self .topo_fit_weight =float (topo_fit_weight )
        self .use_consistency_guided =bool (use_consistency_guided )
        self .deg_prior =(
        GradientDirectionPrior (cell_size =prior_cell_size ,hidden_channels =prior_hidden_channels )
        if use_prior_fit_conv 
        else None 
        )
        self .topo_prior =TopologyDirectionPrior ()if use_topo_fit_conv else None 
        self .stem =ConvBNAct (in_channels ,out_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam )
        self .diff_proj =nn .Sequential (
        ConvBNAct (out_channels *4 ,out_channels ,1 ),
        ConvBNAct (out_channels ,out_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        )
        self .refine =FiTConv2d (out_channels ,out_channels ,num_points =fit_conv_points ,direction_adaptive =True )
        self .shared_refine =(
        FiTConv2d (out_channels ,out_channels ,num_points =fit_conv_points ,direction_adaptive =True )
        if self .use_consistency_guided 
        else None 
        )
        self .shared_prior =(
        GradientDirectionPrior (cell_size =prior_cell_size ,hidden_channels =prior_hidden_channels )
        if self .use_consistency_guided 
        else None 
        )
        self .seam_gate =SeamSuppressionGate (out_channels )if use_seam_suppression else nn .Identity ()
        self .scale =nn .Parameter (torch .tensor (0.5 ))

    @staticmethod 
    def difference_cues (x ):
        center =x -F .avg_pool2d (x ,kernel_size =3 ,stride =1 ,padding =1 )
        h_diff =x -F .avg_pool2d (x ,kernel_size =(1 ,5 ),stride =1 ,padding =(0 ,2 ))
        v_diff =x -F .avg_pool2d (x ,kernel_size =(5 ,1 ),stride =1 ,padding =(2 ,0 ))
        return center ,h_diff ,v_diff 

    @staticmethod 
    def blend_private_shared (agreement_map ,private_strength ,shared_strength ,like ):
        if agreement_map is None :
            return like .new_ones ((like .shape [0 ],1 ,like .shape [2 ],like .shape [3 ])),like .new_zeros (
            (like .shape [0 ],1 ,like .shape [2 ],like .shape [3 ])
            )
        private_strength =max (float (private_strength ),1.0e-3 )
        shared_strength =max (float (shared_strength ),0.0 )
        agreement =agreement_map .clamp (0.0 ,1.0 ).to (device =like .device ,dtype =like .dtype )
        private_weight =private_strength *(1.0 -0.5 *agreement )
        shared_weight =shared_strength *agreement 
        denom =(private_weight +shared_weight ).clamp_min (1.0e-6 )
        return private_weight /denom ,shared_weight /denom 

    def forward (self ,x ,agreement_map =None ,shared_strength =0.0 ,private_strength =1.0 ):
        feat =self .stem (x )
        center ,h_diff ,v_diff =self .difference_cues (feat )
        cue =self .diff_proj (torch .cat ([feat ,center ,h_diff ,v_diff ],dim =1 ))
        direction_prior =None 
        if self .deg_prior is not None :
            direction_prior =self .deg_prior (cue )*self .deg_weight 
        if self .topo_prior is not None :
            topo_prior =self .topo_prior (cue )*self .topo_fit_weight 
            direction_prior =topo_prior if direction_prior is None else direction_prior +topo_prior 
        private_refined =self .refine (cue ,direction_prior =direction_prior )
        if self .use_consistency_guided and self .shared_refine is not None :
            if agreement_map is not None and agreement_map .shape [-2 :]!=cue .shape [-2 :]:
                agreement_map =F .interpolate (agreement_map ,size =cue .shape [-2 :],mode ="bilinear",align_corners =False )
            private_mix ,shared_mix =self .blend_private_shared (
            agreement_map ,
            private_strength =private_strength ,
            shared_strength =shared_strength ,
            like =cue ,
            )
            agreement =agreement_map .clamp (0.0 ,1.0 ).to (device =cue .device ,dtype =cue .dtype )
            shared_prior =self .shared_prior (cue )*max (float (shared_strength ),0.0 )
            shared_refined =self .shared_refine (cue *(0.5 +0.5 *agreement ),direction_prior =shared_prior )
            refined =private_mix *private_refined +shared_mix *shared_refined 
        else :
            refined =private_refined 
        refined =self .seam_gate (refined )
        return feat +torch .sigmoid (self .scale )*refined 


class IRThermalFiTConvBlock (nn .Module ):
    """IR-specific FiTConv block using thermal contrast, polarity and low-frequency cues."""

    def __init__ (
    self ,
    in_channels ,
    out_channels ,
    fit_conv_points =5 ,
    use_prior_fit_conv =False ,
    use_topo_fit_conv =False ,
    deg_weight =0.35 ,
    topo_fit_weight =0.25 ,
    prior_cell_size =7 ,
    prior_hidden_channels =8 ,
    use_consistency_guided =False ,
    use_reparam =False ,
    deploy_reparam =False ,
    freq_size =8 ,
    ):
        super ().__init__ ()
        self .deg_weight =float (deg_weight )
        self .topo_fit_weight =float (topo_fit_weight )
        self .use_consistency_guided =bool (use_consistency_guided )
        self .deg_prior =(
        GradientDirectionPrior (cell_size =prior_cell_size ,hidden_channels =prior_hidden_channels )
        if use_prior_fit_conv 
        else None 
        )
        self .topo_prior =TopologyDirectionPrior ()if use_topo_fit_conv else None 
        self .stem =ConvBNAct (in_channels ,out_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam )
        self .contrast_proj =nn .Sequential (
        ConvBNAct (out_channels *4 ,out_channels ,1 ),
        ConvBNAct (out_channels ,out_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        )
        self .low_freq =SpatialFrequencyGateDescriptor (out_channels =4 ,freq_size =freq_size )
        self .gate =nn .Sequential (
        ConvBNAct (8 ,out_channels ,1 ),
        nn .Conv2d (out_channels ,1 ,kernel_size =1 ),
        nn .Sigmoid (),
        )
        self .refine =FiTConv2d (out_channels ,out_channels ,num_points =fit_conv_points ,direction_adaptive =True )
        self .shared_refine =(
        FiTConv2d (out_channels ,out_channels ,num_points =fit_conv_points ,direction_adaptive =True )
        if self .use_consistency_guided 
        else None 
        )
        self .shared_prior =(
        GradientDirectionPrior (cell_size =prior_cell_size ,hidden_channels =prior_hidden_channels )
        if self .use_consistency_guided 
        else None 
        )
        self .scale =nn .Parameter (torch .tensor (0.5 ))

    @staticmethod 
    def contrast (x ,kernel_size ):
        return x -F .avg_pool2d (x ,kernel_size =kernel_size ,stride =1 ,padding =kernel_size //2 )

    @staticmethod 
    def blend_private_shared (agreement_map ,private_strength ,shared_strength ,like ):
        if agreement_map is None :
            return like .new_ones ((like .shape [0 ],1 ,like .shape [2 ],like .shape [3 ])),like .new_zeros (
            (like .shape [0 ],1 ,like .shape [2 ],like .shape [3 ])
            )
        private_strength =max (float (private_strength ),1.0e-3 )
        shared_strength =max (float (shared_strength ),0.0 )
        agreement =agreement_map .clamp (0.0 ,1.0 ).to (device =like .device ,dtype =like .dtype )
        private_weight =private_strength *(1.0 -0.5 *agreement )
        shared_weight =shared_strength *agreement 
        denom =(private_weight +shared_weight ).clamp_min (1.0e-6 )
        return private_weight /denom ,shared_weight /denom 

    def forward (self ,x ,agreement_map =None ,shared_strength =0.0 ,private_strength =1.0 ):
        feat =self .stem (x )
        c3 =self .contrast (feat ,3 )
        c5 =self .contrast (feat ,5 )
        c7 =self .contrast (feat ,7 )
        contrast_feat =self .contrast_proj (torch .cat ([feat ,c3 ,c5 ,c7 ],dim =1 ))

        thermal =feat .mean (dim =1 ,keepdim =True )
        hot =torch .relu (c3 .mean (dim =1 ,keepdim =True ))
        cold =torch .relu (-c3 .mean (dim =1 ,keepdim =True ))
        magnitude =c3 .abs ().mean (dim =1 ,keepdim =True )
        smooth =F .avg_pool2d (thermal ,kernel_size =5 ,stride =1 ,padding =2 )
        low =self .low_freq (feat ,smooth .expand_as (feat ))
        gate =self .gate (torch .cat ([hot ,cold ,magnitude ,thermal -smooth ,low ],dim =1 ))

        direction_prior =None 
        if self .deg_prior is not None :
            direction_prior =self .deg_prior (contrast_feat )*self .deg_weight 
        if self .topo_prior is not None :
            topo_prior =self .topo_prior (contrast_feat )*self .topo_fit_weight 
            direction_prior =topo_prior if direction_prior is None else direction_prior +topo_prior 
        private_refined =self .refine (contrast_feat ,direction_prior =direction_prior )
        if self .use_consistency_guided and self .shared_refine is not None :
            if agreement_map is not None and agreement_map .shape [-2 :]!=contrast_feat .shape [-2 :]:
                agreement_map =F .interpolate (
                agreement_map ,
                size =contrast_feat .shape [-2 :],
                mode ="bilinear",
                align_corners =False ,
                )
            private_mix ,shared_mix =self .blend_private_shared (
            agreement_map ,
            private_strength =private_strength ,
            shared_strength =shared_strength ,
            like =contrast_feat ,
            )
            agreement =agreement_map .clamp (0.0 ,1.0 ).to (device =contrast_feat .device ,dtype =contrast_feat .dtype )
            shared_prior =self .shared_prior (contrast_feat )*max (float (shared_strength ),0.0 )
            shared_refined =self .shared_refine (
            contrast_feat *(0.5 +0.5 *agreement ),
            direction_prior =shared_prior ,
            )
            refined =private_mix *private_refined +shared_mix *shared_refined 
        else :
            refined =private_refined 
        return feat +torch .sigmoid (self .scale )*gate *refined 


class LocalAgreementEstimator (nn .Module ):
    """Lightweight local agreement estimator for registered RGB/IR features."""

    def __init__ (self ,in_channels ,hidden_channels =8 ,local_kernel =5 ,eps =1.0e-6 ):
        super ().__init__ ()
        hidden_channels =max (1 ,int (hidden_channels ))
        local_kernel =max (1 ,int (local_kernel ))
        if local_kernel %2 ==0 :
            local_kernel +=1 
        self .local_kernel =local_kernel 
        self .eps =float (eps )
        self .detail_proj =ConvBNAct (in_channels ,hidden_channels ,1 )
        self .stable_proj =ConvBNAct (in_channels ,hidden_channels ,1 )

    def smooth (self ,x ):
        if self .local_kernel <=1 :
            return x 
        return F .avg_pool2d (x ,kernel_size =self .local_kernel ,stride =1 ,padding =self .local_kernel //2 )

    def forward (self ,detail_feat ,stable_feat ):
        detail =self .smooth (self .detail_proj (detail_feat ))
        stable =self .smooth (self .stable_proj (stable_feat ))
        cosine =F .cosine_similarity (detail ,stable ,dim =1 ,eps =self .eps ).unsqueeze (1 )
        return ((cosine +1.0 )*0.5 ).clamp (0.0 ,1.0 )


class CrossModalOffsetBridge (nn .Module ):
    """Low-resolution cross-modal sampling bridge for strictly registered RGB/IR pairs."""

    def __init__ (self ,channels ,max_offset =2.0 ):
        super ().__init__ ()
        self .max_offset =max_offset 
        self .flow =nn .Conv2d (channels *2 ,4 ,kernel_size =3 ,padding =1 ,bias =True )
        self .gate =nn .Sequential (
        ConvBNAct (channels *2 ,channels ,1 ),
        nn .Conv2d (channels ,2 ,kernel_size =1 ),
        nn .Sigmoid (),
        )
        self .detail_proj =ConvBNAct (channels ,channels ,1 )
        self .stable_proj =ConvBNAct (channels ,channels ,1 )
        nn .init .zeros_ (self .flow .weight )
        nn .init .zeros_ (self .flow .bias )
        nn .init .constant_ (self .gate [-2 ].bias ,-2.0 )

    @staticmethod 
    def sample_with_flow (x ,flow ,max_offset ):
        b ,_ ,h ,w =x .shape 
        yy ,xx =torch .meshgrid (
        torch .linspace (-1.0 ,1.0 ,h ,device =x .device ,dtype =x .dtype ),
        torch .linspace (-1.0 ,1.0 ,w ,device =x .device ,dtype =x .dtype ),
        indexing ="ij",
        )
        base =torch .stack ([xx ,yy ],dim =-1 ).view (1 ,h ,w ,2 ).expand (b ,h ,w ,2 )
        flow =torch .tanh (flow )*max_offset 
        flow_x =2.0 *flow [:,0 ]/max (w -1 ,1 )
        flow_y =2.0 *flow [:,1 ]/max (h -1 ,1 )
        grid =base +torch .stack ([flow_x ,flow_y ],dim =-1 )
        return F .grid_sample (x ,grid ,mode ="bilinear",padding_mode ="border",align_corners =True )

    def forward (self ,detail_feat ,stable_feat ):
        fused =torch .cat ([detail_feat ,stable_feat ],dim =1 )
        flow =self .flow (fused )
        gates =self .gate (fused )
        stable_to_detail =self .sample_with_flow (stable_feat ,flow [:,0 :2 ],self .max_offset )
        detail_to_stable =self .sample_with_flow (detail_feat ,flow [:,2 :4 ],self .max_offset )
        detail =detail_feat +gates [:,0 :1 ]*self .stable_proj (stable_to_detail )
        stable =stable_feat +gates [:,1 :2 ]*self .detail_proj (detail_to_stable )
        return detail ,stable 


class PlainEncoderBlock (nn .Module ):
    """普通卷积 encoder，可按配置打开 FiTConv 细长采样。"""

    def __init__ (
    self ,
    in_channels ,
    out_channels ,
    use_fit_conv =False ,
    fit_conv_points =5 ,
    directional_fit_conv =False ,
    use_topo_fit_conv =False ,
    topo_fit_weight =0.35 ,
    use_reparam =False ,
    deploy_reparam =False ,
    ):
        super ().__init__ ()
        self .topo_prior =TopologyDirectionPrior ()if (use_fit_conv and directional_fit_conv and use_topo_fit_conv )else None 
        self .topo_fit_weight =float (topo_fit_weight )
        refine =(
        FiTConv2d (
        out_channels ,
        out_channels ,
        num_points =fit_conv_points ,
        direction_adaptive =directional_fit_conv ,
        )
        if use_fit_conv 
        else ConvBNAct (out_channels ,out_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam )
        )
        self .block =nn .Sequential (
        ConvBNAct (in_channels ,out_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        refine ,
        )

    def forward (self ,x ,agreement_map =None ,shared_strength =0.0 ,private_strength =1.0 ):
        feat =self .block [0 ](x )
        if isinstance (self .block [1 ],FiTConv2d ):
            direction_prior =None 
            if self .topo_prior is not None :
                direction_prior =self .topo_prior (feat )*self .topo_fit_weight 
            return self .block [1 ](feat ,direction_prior =direction_prior )
        return self .block [1 ](feat )


def make_encoder_block (
in_channels ,
out_channels ,
conv_type ="auto",
use_fit_conv =False ,
fit_conv_points =5 ,
directional_fit_conv =False ,
use_seam_suppression =False ,
use_prior_fit_conv =False ,
use_topo_fit_conv =False ,
deg_weight =0.0 ,
topo_fit_weight =0.35 ,
prior_cell_size =7 ,
prior_hidden_channels =8 ,
use_consistency_guided =False ,
use_reparam =False ,
deploy_reparam =False ,
gate_descriptor_freq_size =8 ,
):
    if conv_type in [None ,"auto"]:
        conv_type ="directional_fit_conv"if use_fit_conv and directional_fit_conv else "fit_conv"if use_fit_conv else "plain"
    if conv_type =="rgb_detail_fit_conv":
        return RGBDetailFiTConvBlock (
        in_channels ,
        out_channels ,
        fit_conv_points =fit_conv_points ,
        use_seam_suppression =use_seam_suppression ,
        use_prior_fit_conv =use_prior_fit_conv ,
        use_topo_fit_conv =use_topo_fit_conv ,
        deg_weight =deg_weight ,
        topo_fit_weight =topo_fit_weight ,
        prior_cell_size =prior_cell_size ,
        prior_hidden_channels =prior_hidden_channels ,
        use_consistency_guided =use_consistency_guided ,
        use_reparam =use_reparam ,
        deploy_reparam =deploy_reparam ,
        )
    if conv_type =="ir_thermal_fit_conv":
        return IRThermalFiTConvBlock (
        in_channels ,
        out_channels ,
        fit_conv_points =fit_conv_points ,
        use_prior_fit_conv =use_prior_fit_conv ,
        use_topo_fit_conv =use_topo_fit_conv ,
        deg_weight =deg_weight ,
        topo_fit_weight =topo_fit_weight ,
        prior_cell_size =prior_cell_size ,
        prior_hidden_channels =prior_hidden_channels ,
        use_consistency_guided =use_consistency_guided ,
        use_reparam =use_reparam ,
        deploy_reparam =deploy_reparam ,
        freq_size =gate_descriptor_freq_size ,
        )
    if conv_type =="directional_fit_conv":
        return PlainEncoderBlock (
        in_channels ,
        out_channels ,
        use_fit_conv =True ,
        fit_conv_points =fit_conv_points ,
        directional_fit_conv =True ,
        use_topo_fit_conv =use_topo_fit_conv ,
        topo_fit_weight =topo_fit_weight ,
        use_reparam =use_reparam ,
        deploy_reparam =deploy_reparam ,
        )
    if conv_type =="fit_conv":
        return PlainEncoderBlock (
        in_channels ,
        out_channels ,
        use_fit_conv =True ,
        fit_conv_points =fit_conv_points ,
        directional_fit_conv =False ,
        use_reparam =use_reparam ,
        deploy_reparam =deploy_reparam ,
        )
    return PlainEncoderBlock (
    in_channels ,
    out_channels ,
    use_fit_conv =False ,
    fit_conv_points =fit_conv_points ,
    directional_fit_conv =False ,
    use_reparam =use_reparam ,
    deploy_reparam =deploy_reparam ,
    )


class ConvBottleneck (nn .Module ):

    def __init__ (self ,in_channels ,out_channels ,use_reparam =False ,deploy_reparam =False ):
        super ().__init__ ()
        self .in_proj =ConvBNAct (in_channels ,out_channels ,1 )
        self .block =nn .Sequential (
        ConvBNAct (out_channels ,out_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        ConvBNAct (out_channels ,out_channels ,3 ,act =False ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        )
        self .act =nn .GELU ()

    def forward (self ,x ):
        x =self .in_proj (x )
        return self .act (self .block (x )+x )


class TokenMixerLite (nn .Module ):
    """Stable bottleneck-only token mixer without extra dependencies."""

    def __init__ (
    self ,
    channels ,
    token_grid =8 ,
    num_heads =4 ,
    mlp_ratio =1.5 ,
    residual_init =-3.0 ,
    use_reparam =False ,
    deploy_reparam =False ,
    ):
        super ().__init__ ()
        self .channels =int (channels )
        self .token_grid =max (1 ,int (token_grid ))
        heads =max (1 ,int (num_heads ))
        while heads >1 and self .channels %heads !=0 :
            heads -=1 
        self .heads =heads 

        self .local =nn .Sequential (
        nn .Conv2d (self .channels ,self .channels ,3 ,padding =1 ,groups =self .channels ,bias =False ),
        nn .BatchNorm2d (self .channels ),
        nn .GELU (),
        nn .Conv2d (self .channels ,self .channels ,1 ,bias =False ),
        nn .BatchNorm2d (self .channels ),
        nn .GELU (),
        )
        self .norm1 =nn .LayerNorm (self .channels )
        self .norm2 =nn .LayerNorm (self .channels )
        self .attn =nn .MultiheadAttention (self .channels ,self .heads ,batch_first =True )
        hidden =max (self .channels ,int (round (self .channels *float (mlp_ratio ))))
        self .ffn =nn .Sequential (
        nn .Linear (self .channels ,hidden ),
        nn .GELU (),
        nn .Linear (hidden ,self .channels ),
        )
        self .proj =ConvBNAct (self .channels *2 ,self .channels ,1 ,use_reparam =use_reparam ,deploy =deploy_reparam )
        self .scale =nn .Parameter (torch .tensor (float (residual_init )))

    def forward (self ,x ):
        b ,c ,h ,w =x .shape 
        local =self .local (x )
        gh =max (1 ,min (self .token_grid ,h ))
        gw =max (1 ,min (self .token_grid ,w ))
        pooled =F .adaptive_avg_pool2d (x ,(gh ,gw ))
        tokens =pooled .flatten (2 ).transpose (1 ,2 )

        tokens_norm =self .norm1 (tokens )
        attn_out ,_ =self .attn (tokens_norm ,tokens_norm ,tokens_norm ,need_weights =False )
        tokens =tokens +attn_out 
        tokens =tokens +self .ffn (self .norm2 (tokens ))

        global_map =tokens .transpose (1 ,2 ).reshape (b ,c ,gh ,gw )
        if global_map .shape [-2 :]!=(h ,w ):
            global_map =F .interpolate (global_map ,size =(h ,w ),mode ="bilinear",align_corners =False )
        y =self .proj (torch .cat ([local ,global_map ],dim =1 ))
        return x +torch .sigmoid (self .scale )*y 


class BilinearUpBlock (nn .Module ):
    """普通 decoder：双线性上采样 + 两层 3x3 卷积。"""

    def __init__ (self ,in_channels ,skip_channels ,out_channels ,use_reparam =False ,deploy_reparam =False ):
        super ().__init__ ()
        self .proj =ConvBNAct (in_channels ,out_channels ,1 )
        self .fuse =nn .Sequential (
        ConvBNAct (
        out_channels +skip_channels ,
        out_channels ,
        3 ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        ConvBNAct (out_channels ,out_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        )

    def forward (self ,x ,skip ):
        x =self .proj (x )
        x =F .interpolate (x ,scale_factor =2.0 ,mode ="bilinear",align_corners =False )
        if x .shape [-2 :]!=skip .shape [-2 :]:
            x =F .interpolate (x ,size =skip .shape [-2 :],mode ="bilinear",align_corners =False )
        return self .fuse (torch .cat ([skip ,x ],dim =1 ))


class DynamicSampleUpBlock (nn .Module ):
    """Dynamic Sample decoder block: 1x1 projection + dynamic upsample + local fusion."""

    def __init__ (
    self ,
    in_channels ,
    skip_channels ,
    out_channels ,
    groups =4 ,
    use_reparam =False ,
    deploy_reparam =False ,
    ):
        super ().__init__ ()
        self .proj =ConvBNAct (in_channels ,out_channels ,1 )
        self .up =DynamicSample (out_channels ,scale =2 ,groups =groups )
        self .fuse =nn .Sequential (
        ConvBNAct (
        out_channels +skip_channels ,
        out_channels ,
        3 ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        ConvBNAct (out_channels ,out_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        )

    def forward (self ,x ,skip ):
        x =self .proj (x )
        x =self .up (x )
        if x .shape [-2 :]!=skip .shape [-2 :]:
            x =F .interpolate (x ,size =skip .shape [-2 :],mode ="bilinear",align_corners =False )
        return self .fuse (torch .cat ([skip ,x ],dim =1 ))


class FourierBoundaryCrossAttentionSTMB (nn .Module ):
    """
    Detail -> stable bridge that transfers only RGB/detail boundary residuals.

    The old STMB injects projected detail features through a gated residual path.
    This block first extracts high-pass detail residuals, lets stable residuals query
    detail frequency responses, then blends a boundary-specific candidate into the
    stable branch. It is designed for RGB-T cases where IR/TIR may contain thermal
    pseudo-boundaries and raw cross-modal injection is risky.
    """

    def __init__ (
    self ,
    src_channels ,
    tgt_channels ,
    freq_size =16 ,
    attn_channels =None ,
    use_reparam =False ,
    deploy_reparam =False ,
    ):
        super ().__init__ ()
        self .freq_size =int (freq_size )
        attn_channels =attn_channels or max (16 ,min (64 ,tgt_channels //4 ))
        self .attn_channels =attn_channels 

        self .source_proj =ConvBNAct (src_channels ,tgt_channels ,1 )
        self .q_proj =nn .Conv2d (tgt_channels ,attn_channels ,kernel_size =1 ,bias =False )
        self .k_proj =nn .Conv2d (tgt_channels ,attn_channels ,kernel_size =1 ,bias =False )
        self .v_proj =nn .Conv2d (tgt_channels ,attn_channels ,kernel_size =1 ,bias =False )
        self .freq_out =ConvBNAct (attn_channels ,tgt_channels ,1 )

        self .boundary_proj =nn .Sequential (
        ConvBNAct (tgt_channels *2 ,tgt_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        ConvBNAct (tgt_channels ,tgt_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        )
        self .gate =nn .Sequential (
        ConvBNAct (tgt_channels *3 +3 ,tgt_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        nn .Conv2d (tgt_channels ,tgt_channels ,1 ),
        nn .Sigmoid (),
        )
        self .fuse =nn .Sequential (
        ConvBNAct (tgt_channels *3 ,tgt_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        ConvBNAct (tgt_channels ,tgt_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        )
        self .scale =nn .Parameter (torch .tensor (-2.0 ))

    @staticmethod 
    def boundary_residual (x ):
        return x -F .avg_pool2d (x ,kernel_size =3 ,stride =1 ,padding =1 )

    @staticmethod 
    def normalize_map (x ):
        scale =x .detach ().mean (dim =(2 ,3 ),keepdim =True ).clamp_min (1e-6 )
        return x /scale 

    def frequency_magnitude (self ,x ):
        size =min (self .freq_size ,x .shape [-2 ],x .shape [-1 ])
        pooled =F .adaptive_avg_pool2d (x ,(size ,size ))
        freq =torch .fft .rfft2 (pooled ,norm ="ortho")
        mag =torch .log1p (torch .abs (freq ))
        return self .normalize_map (mag )

    def frequency_cross_attention (self ,detail_residual ,stable_residual ):
        detail_freq =self .frequency_magnitude (detail_residual )
        stable_freq =self .frequency_magnitude (stable_residual )

        q =self .q_proj (stable_freq ).flatten (2 ).transpose (1 ,2 )
        k =self .k_proj (detail_freq ).flatten (2 )
        v =self .v_proj (detail_freq ).flatten (2 ).transpose (1 ,2 )
        attn =torch .softmax (torch .bmm (q ,k )/math .sqrt (float (self .attn_channels )),dim =-1 )
        context =torch .bmm (attn ,v ).transpose (1 ,2 )
        context =context .view (
        stable_residual .shape [0 ],
        self .attn_channels ,
        detail_freq .shape [-2 ],
        detail_freq .shape [-1 ],
        )
        context =self .freq_out (context )
        return F .interpolate (context ,size =stable_residual .shape [-2 :],mode ="bilinear",align_corners =False )

    def forward (self ,detail_feat ,stable_feat ):
        detail =self .source_proj (detail_feat )
        if detail .shape [-2 :]!=stable_feat .shape [-2 :]:
            detail =F .interpolate (detail ,size =stable_feat .shape [-2 :],mode ="bilinear",align_corners =False )

        detail_residual =self .boundary_residual (detail )
        stable_residual =self .boundary_residual (stable_feat )
        freq_context =self .frequency_cross_attention (detail_residual ,stable_residual )

        detail_edge =self .normalize_map (detail_residual .abs ().mean (dim =1 ,keepdim =True ))
        stable_edge =self .normalize_map (stable_residual .abs ().mean (dim =1 ,keepdim =True ))
        conflict =self .normalize_map ((detail -stable_feat ).abs ().mean (dim =1 ,keepdim =True ))

        boundary_candidate =self .boundary_proj (torch .cat ([detail_residual ,freq_context ],dim =1 ))
        gate_input =torch .cat (
        [stable_feat ,boundary_candidate ,freq_context ,detail_edge ,stable_edge ,conflict ],
        dim =1 ,
        )
        alpha =torch .sigmoid (self .scale )*self .gate (gate_input )
        fused =self .fuse (torch .cat ([stable_feat ,boundary_candidate *alpha ,freq_context *alpha ],dim =1 ))
        return stable_feat *(1.0 -alpha )+fused *alpha 


class AERBlock (nn .Module ):
    """
    Dynamic asymmetric fusion driven by local cross-modal reliability.

    This block is deliberately not a full blending gate. It predicts a local
    direction among detail->stable, stable->detail, and suppress. Cross-modal
    updates are generated from high-pass boundary residuals only, so the selected
    source corrects the target without collapsing both modalities into one pool.
    """

    def __init__ (
    self ,
    channels ,
    level =0 ,
    use_reparam =False ,
    deploy_reparam =False ,
    use_event_trigger =False ,
    trigger_threshold =0.15 ,
    trigger_hard_inference =True ,
    trigger_block_size =1 ,
    use_residual_calibration =False ,
    residual_calibration_iters =4 ,
    residual_calibration_identity_bias =1.5 ,
    residual_calibration_eps =1e-6 ,
    use_mgu_update =False ,
    mgu_ratio =8 ,
    mgu_min_channels =8 ,
    mgu_kernel_size =5 ,
    mgu_residual_init =-3.0 ,
    mgu_scale_cap =0.25 ,
    mgu_gate_init =0.0 ,
    mgu_norm ="group",
    mgu_rms_guard =True ,
    mgu_rms_min =0.5 ,
    mgu_rms_max =1.5 ,
    use_topo_evidence =False ,
    topo_evidence_weight =0.35 ,
    topo_trigger_weight =0.20 ,
    topo_suppress_weight =0.20 ,
    use_progressive_reliability =False ,
    reliability_cue_channels =8 ,
    reliability_local_kernel =5 ,
    stable_to_detail_cap =0.03 ,
    reliability_bias =0.0 ,
    suppress_reliability_discount =0.5 ,
    use_bag_boundary_prior =False ,
    bag_boundary_hidden_channels =0 ,
    bag_detail_gain =0.35 ,
    bag_stable_to_detail_discount =0.85 ,
    bag_suppress_discount =0.40 ,
    bag_trigger_gain =0.15 ,
    bag_scale_init =-2.0 ,
    force_no_suppress =False ,
    sra_direction_mode ="adaptive",
    ):
        super ().__init__ ()
        self .level =int (level )
        self .use_event_trigger =use_event_trigger 
        self .trigger_threshold =float (trigger_threshold )
        self .trigger_hard_inference =trigger_hard_inference 
        self .trigger_block_size =max (1 ,int (trigger_block_size ))
        self .use_residual_calibration =bool (use_residual_calibration )
        self .use_mgu_update =bool (use_mgu_update )
        self .use_topo_evidence =bool (use_topo_evidence )
        self .topo_evidence_weight =float (topo_evidence_weight )
        self .topo_trigger_weight =float (topo_trigger_weight )
        self .topo_suppress_weight =float (topo_suppress_weight )
        self .use_progressive_reliability =bool (use_progressive_reliability )
        self .reliability_local_kernel =max (1 ,int (reliability_local_kernel ))
        self .stable_to_detail_cap =float (stable_to_detail_cap )
        self .reliability_bias =float (reliability_bias )
        self .suppress_reliability_discount =float (suppress_reliability_discount )
        self .use_bag_boundary_prior =bool (use_bag_boundary_prior )
        self .bag_detail_gain =float (bag_detail_gain )
        self .bag_stable_to_detail_discount =float (bag_stable_to_detail_discount )
        self .bag_suppress_discount =float (bag_suppress_discount )
        self .bag_trigger_gain =float (bag_trigger_gain )
        self .force_no_suppress =bool (force_no_suppress )
        self .sra_direction_mode =str (sra_direction_mode )
        if self .sra_direction_mode not in {"adaptive","equal"}:
            raise ValueError ("sra_direction_mode must be adaptive or equal")
        self .topo_evidence =TopologyEvidence ()if self .use_topo_evidence else None 
        self .reliability_agreement =(
        LocalAgreementEstimator (
        channels ,
        hidden_channels =reliability_cue_channels ,
        local_kernel =self .reliability_local_kernel ,
        )
        if self .use_progressive_reliability 
        else None 
        )
        cue_channels =channels *4 +3 +(5 if self .use_topo_evidence else 0 )+(
        5 if self .use_progressive_reliability else 0 
        )
        self .direction_head =nn .Sequential (
        ConvBNAct (cue_channels ,channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        nn .Conv2d (channels ,3 ,1 ),
        )
        self .channel_gate =nn .Sequential (
        ConvBNAct (cue_channels ,channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        nn .Conv2d (channels ,channels *2 ,1 ),
        nn .Sigmoid (),
        )

        def make_update_branch ():
            layers =[
            ConvBNAct (channels ,channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
            ConvBNAct (channels ,channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
            ]
            if self .use_mgu_update :
                layers .append (
                EvidencePreservingMorphologyUpdate (
                channels ,
                ratio =mgu_ratio ,
                min_channels =mgu_min_channels ,
                kernel_size =mgu_kernel_size ,
                residual_init =mgu_residual_init ,
                scale_cap =mgu_scale_cap ,
                gate_init =mgu_gate_init ,
                norm_type =mgu_norm ,
                rms_guard =mgu_rms_guard ,
                rms_min =mgu_rms_min ,
                rms_max =mgu_rms_max ,
                )
                )
            return nn .Sequential (*layers )

        self .detail_update =make_update_branch ()
        self .stable_update =make_update_branch ()
        self .scale =nn .Parameter (torch .tensor (-2.0 ))
        if self .use_bag_boundary_prior :
            bag_hidden =int (bag_boundary_hidden_channels )if int (bag_boundary_hidden_channels )>0 else max (
            channels //8 ,8 
            )
            bag_in_channels =channels *2 +3 +(1 if self .use_progressive_reliability else 0 )
            self .bag_boundary_head =nn .Sequential (
            ConvBNAct (bag_in_channels ,bag_hidden ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
            nn .Conv2d (bag_hidden ,1 ,1 ),
            )
            nn .init .constant_ (self .bag_boundary_head [-1 ].bias ,-1.0 )
            self .bag_scale =nn .Parameter (torch .tensor (float (bag_scale_init )))
        else :
            self .bag_boundary_head =None 
            self .bag_scale =None 
        if self .use_residual_calibration :
            self .dsrc_detail =ResidualCalibrationGate (
            sinkhorn_iters =residual_calibration_iters ,
            identity_bias =residual_calibration_identity_bias ,
            eps =residual_calibration_eps ,
            )
            self .dsrc_stable =ResidualCalibrationGate (
            sinkhorn_iters =residual_calibration_iters ,
            identity_bias =residual_calibration_identity_bias ,
            eps =residual_calibration_eps ,
            )
        else :
            self .dsrc_detail =None 
            self .dsrc_stable =None 

    @staticmethod 
    def boundary_residual (x ):
        return x -F .avg_pool2d (x ,kernel_size =3 ,stride =1 ,padding =1 )

    @staticmethod 
    def normalize_hint (x ):
        scale =x .detach ().mean (dim =(2 ,3 ),keepdim =True ).clamp_min (1e-6 )
        return x /scale 

    def local_variance (self ,x ):
        kernel =self .reliability_local_kernel 
        if kernel %2 ==0 :
            kernel +=1 
        mean =x .mean (dim =1 ,keepdim =True )
        mu =F .avg_pool2d (mean ,kernel_size =kernel ,stride =1 ,padding =kernel //2 )
        mu2 =F .avg_pool2d (mean *mean ,kernel_size =kernel ,stride =1 ,padding =kernel //2 )
        return torch .clamp (mu2 -mu *mu ,min =0.0 )

    def progressive_direction_policy (
    self ,
    d2s_weight ,
    s2d_weight ,
    suppress_weight ,
    detail_reliability ,
    stable_reliability ,
    agreement ,
    ):
        if not self .use_progressive_reliability :
            return d2s_weight ,s2d_weight ,suppress_weight 

        if self .level ==2 :
            d2s_weight =d2s_weight *(1.0 +0.40 *detail_reliability )
            s2d_weight =s2d_weight *0.0 
            suppress_weight =suppress_weight *(0.95 +0.05 *(1.0 -agreement ))
        elif self .level ==3 :
            d2s_weight =d2s_weight *(1.0 +0.25 *detail_reliability )
            s2d_weight =s2d_weight *(0.30 +0.20 *stable_reliability )
            suppress_weight =suppress_weight *0.90 
        elif self .level >=4 :
            d2s_weight =d2s_weight *(1.0 +0.30 *detail_reliability +0.20 *agreement )
            s2d_weight =s2d_weight *0.0 
            suppress_weight =suppress_weight *(0.85 +0.10 *(1.0 -agreement ))
        else :
            d2s_weight =d2s_weight *(1.0 +0.25 *detail_reliability )
            s2d_weight =s2d_weight *0.0 

        total =(d2s_weight +s2d_weight +suppress_weight ).clamp_min (1.0e-6 )
        return d2s_weight /total ,s2d_weight /total ,suppress_weight /total 

    def reliability_discount (
    self ,
    d2s_weight ,
    s2d_weight ,
    suppress_weight ,
    detail_reliability ,
    stable_reliability ,
    agreement ,
    ):
        if not self .use_progressive_reliability :
            return d2s_weight ,s2d_weight ,suppress_weight ,(detail_reliability -stable_reliability ).abs ()

        reliability_gap =(detail_reliability -stable_reliability ).abs ()
        suppress_discount =(1.0 -self .suppress_reliability_discount *reliability_gap ).clamp (0.20 ,1.0 )
        suppressed =suppress_weight 
        suppress_weight =suppress_weight *suppress_discount 
        released =(suppressed -suppress_weight ).clamp_min (0.0 )

        detail_wins =(detail_reliability >=stable_reliability ).to (dtype =d2s_weight .dtype )
        allow_s2d =1.0 if self .level ==3 else 0.0 
        d2s_weight =d2s_weight +released *(
        detail_wins +(1.0 -detail_wins )*(1.0 -allow_s2d )
        )*(0.60 +0.40 *agreement )
        s2d_weight =s2d_weight +released *(1.0 -detail_wins )*allow_s2d *(
        0.35 +0.25 *stable_reliability 
        )

        if self .level ==3 :
            s2d_cap =self .scalar_map (self .stable_to_detail_cap ,s2d_weight )
            overflow =(s2d_weight -s2d_cap ).clamp_min (0.0 )
            s2d_weight =torch .minimum (s2d_weight ,s2d_cap )
            d2s_weight =d2s_weight +overflow *(0.50 +0.50 *detail_reliability )
        else :
            d2s_weight =d2s_weight +s2d_weight 
            s2d_weight =s2d_weight *0.0 

        total =(d2s_weight +s2d_weight +suppress_weight ).clamp_min (1.0e-6 )
        return d2s_weight /total ,s2d_weight /total ,suppress_weight /total ,reliability_gap 

    def make_bag_boundary_prior (
    self ,
    detail_residual ,
    stable_residual ,
    detail_edge ,
    stable_edge ,
    conflict ,
    agreement_hint ,
    ):
        if not self .use_bag_boundary_prior :
            zero =self .scalar_map (0.0 ,detail_edge ).expand_as (detail_edge )
            return zero ,zero ,self .scalar_map (0.0 ,detail_edge )
        prior_inputs =[
        detail_residual ,
        stable_residual ,
        detail_edge ,
        stable_edge ,
        conflict ,
        ]
        if self .use_progressive_reliability :
            prior_inputs .append (agreement_hint )
        boundary_prior =torch .sigmoid (self .bag_boundary_head (torch .cat (prior_inputs ,dim =1 )))
        bag_scale =torch .sigmoid (self .bag_scale )
        effective_prior =boundary_prior *bag_scale 
        return boundary_prior ,effective_prior ,bag_scale 

    def apply_bag_boundary_prior (
    self ,
    d2s_weight ,
    s2d_weight ,
    suppress_weight ,
    effective_prior ,
    ):
        if not self .use_bag_boundary_prior :
            return d2s_weight ,s2d_weight ,suppress_weight 
        d2s_weight =d2s_weight *(1.0 +self .bag_detail_gain *effective_prior )
        s2d_weight =s2d_weight *(1.0 -self .bag_stable_to_detail_discount *effective_prior ).clamp_min (0.05 )
        suppress_weight =suppress_weight *(1.0 -self .bag_suppress_discount *effective_prior ).clamp_min (0.05 )
        total =(d2s_weight +s2d_weight +suppress_weight ).clamp_min (1.0e-6 )
        return d2s_weight /total ,s2d_weight /total ,suppress_weight /total 

    def block_trigger (self ,trigger ):
        if self .trigger_block_size <=1 :
            return trigger 
        block =self .trigger_block_size 
        pooled =F .avg_pool2d (trigger ,kernel_size =block ,stride =block ,ceil_mode =True )
        if not self .training and self .trigger_hard_inference :
            pooled =(pooled >=self .trigger_threshold ).to (trigger .dtype )
        return F .interpolate (pooled ,size =trigger .shape [-2 :],mode ="nearest")

    @staticmethod 
    def scalar_map (value ,like ):
        return torch .as_tensor (value ,dtype =like .dtype ,device =like .device )

    def mgu_stat (self ,attr ,like ):
        values =[]
        for branch in (self .detail_update ,self .stable_update ):
            for module in branch .modules ():
                if isinstance (module ,EvidencePreservingMorphologyUpdate ):
                    value =getattr (module ,attr ,None )
                    if value is not None :
                        values .append (value .to (dtype =like .dtype ,device =like .device ).reshape (()))
        if not values :
            return self .scalar_map (0.0 ,like )
        return torch .stack (values ).mean ()

    def forward (self ,detail_feat ,stable_feat ,return_maps =False ):
        detail_residual =self .boundary_residual (detail_feat )
        stable_residual =self .boundary_residual (stable_feat )
        raw_detail_edge =detail_residual .abs ().mean (dim =1 ,keepdim =True )
        raw_stable_edge =stable_residual .abs ().mean (dim =1 ,keepdim =True )
        raw_conflict =(detail_feat -stable_feat ).abs ().mean (dim =1 ,keepdim =True )
        detail_edge =self .normalize_hint (raw_detail_edge )
        stable_edge =self .normalize_hint (raw_stable_edge )
        conflict =self .normalize_hint (raw_conflict )
        if self .use_progressive_reliability :
            agreement =self .reliability_agreement (detail_feat ,stable_feat )
            agreement_hint =self .normalize_hint (agreement )
            detail_variance =self .normalize_hint (self .local_variance (detail_residual ))
            stable_variance =self .normalize_hint (self .local_variance (stable_residual ))
            detail_reliability =torch .sigmoid (
            self .reliability_bias 
            +0.90 *detail_edge 
            +0.45 *agreement_hint 
            -0.75 *conflict 
            -0.30 *detail_variance 
            )
            stable_reliability =torch .sigmoid (
            self .reliability_bias 
            +0.70 *stable_edge 
            +0.45 *agreement_hint 
            -0.75 *conflict 
            -0.30 *stable_variance 
            )
            reliability_cues =[
            agreement ,
            detail_reliability ,
            stable_reliability ,
            detail_variance ,
            stable_variance ,
            ]
        else :
            agreement =self .scalar_map (0.0 ,detail_edge ).expand_as (detail_edge )
            agreement_hint =agreement 
            detail_variance =self .scalar_map (0.0 ,detail_edge ).expand_as (detail_edge )
            stable_variance =self .scalar_map (0.0 ,detail_edge ).expand_as (detail_edge )
            detail_reliability =self .scalar_map (1.0 ,detail_edge ).expand_as (detail_edge )
            stable_reliability =self .scalar_map (1.0 ,detail_edge ).expand_as (detail_edge )
            reliability_cues =[]
        topo =None 
        topo_cues =[]
        if self .topo_evidence is not None :
            topo =self .topo_evidence (detail_feat ,stable_feat )
            topo_cues =[
            topo ["line"],
            topo ["endpoint"],
            topo ["gap"],
            topo ["agreement"],
            topo ["conflict"],
            ]

        cues =torch .cat (
        [
        detail_feat ,
        stable_feat ,
        detail_residual ,
        stable_residual ,
        detail_edge ,
        stable_edge ,
        conflict ,
        ]
        +reliability_cues 
        +topo_cues ,
        dim =1 ,
        )
        direction_logits =self .direction_head (cues )
        if self .use_progressive_reliability :
            direction_logits =direction_logits +torch .cat (
            [
            0.25 *detail_reliability +0.10 *agreement_hint ,
            0.10 *stable_reliability +0.05 *agreement_hint ,
            0.20 *conflict *(1.0 -agreement_hint ),
            ],
            dim =1 ,
            )
        if topo is not None :
            topo_transfer =(topo ["line"]+topo ["endpoint"]+topo ["gap"]+topo ["agreement"])*0.25 
            suppress_hint =topo ["conflict"]*(1.0 -topo ["agreement"]).clamp (0 ,1 )
            direction_bias =torch .cat (
            [
            self .topo_evidence_weight *topo_transfer ,
            torch .zeros_like (topo_transfer ),
            self .topo_suppress_weight *suppress_hint ,
            ],
            dim =1 ,
            )
            direction_logits =direction_logits +direction_bias 
        direction =torch .softmax (direction_logits ,dim =1 )
        d2s_weight =direction [:,0 :1 ]
        s2d_weight =direction [:,1 :2 ]
        suppress_weight =direction [:,2 :3 ]
        d2s_weight ,s2d_weight ,suppress_weight =self .progressive_direction_policy (
        d2s_weight ,
        s2d_weight ,
        suppress_weight ,
        detail_reliability ,
        stable_reliability ,
        agreement_hint ,
        )
        d2s_weight ,s2d_weight ,suppress_weight ,reliability_gap =self .reliability_discount (
        d2s_weight ,
        s2d_weight ,
        suppress_weight ,
        detail_reliability ,
        stable_reliability ,
        agreement_hint ,
        )
        bag_boundary_prior ,bag_effective_prior ,bag_scale =self .make_bag_boundary_prior (
        detail_residual ,
        stable_residual ,
        detail_edge ,
        stable_edge ,
        conflict ,
        agreement_hint ,
        )
        d2s_weight ,s2d_weight ,suppress_weight =self .apply_bag_boundary_prior (
        d2s_weight ,
        s2d_weight ,
        suppress_weight ,
        bag_effective_prior ,
        )
        if self .force_no_suppress :
        # Normalize the two direction logits directly, including when the
        # excluded suppression logit is arbitrarily large.
            writes =torch .softmax (direction_logits [:,:2 ],dim =1 )
            d2s_weight ,s2d_weight =writes [:,:1 ],writes [:,1 :2 ]
            suppress_weight =torch .zeros_like (suppress_weight )
        if self .sra_direction_mode =="equal":
        # Keep suppression unchanged and divide the available write mass.
            d2s_weight =(1.0 -suppress_weight )*0.5 
            s2d_weight =d2s_weight 
        transfer_weight =d2s_weight +s2d_weight 
        trigger_source =torch .clamp ((detail_edge +stable_edge +conflict +agreement_hint )/4.0 ,0.0 ,1.0 )
        if self .use_progressive_reliability :
            trigger_source =torch .clamp (
            trigger_source *(0.75 +0.25 *torch .maximum (detail_reliability ,stable_reliability )),
            0.0 ,
            1.0 ,
            )
        if self .use_bag_boundary_prior :
            trigger_source =torch .clamp (
            trigger_source *(1.0 +self .bag_trigger_gain *bag_effective_prior ),
            0.0 ,
            1.0 ,
            )
        if topo is not None :
            topo_trigger =(topo ["line"]+topo ["endpoint"]+topo ["gap"])/3.0 
            trigger_source =torch .clamp (trigger_source +self .topo_trigger_weight *topo_trigger ,0.0 ,1.0 )
        trigger =transfer_weight *trigger_source 
        raw_d2s_weight =d2s_weight .detach ()
        raw_s2d_weight =s2d_weight .detach ()
        raw_suppress_weight =suppress_weight .detach ()

        if self .use_event_trigger :
            trigger =self .block_trigger (trigger )
            trigger_rate =trigger .mean ()
            hard_skip =(
            (not self .training )
            and self .trigger_hard_inference 
            and float (trigger_rate .detach ().cpu ())<self .trigger_threshold 
            )
            if hard_skip :
                if return_maps :
                    stats ={
                    "raw_detail_to_stable":raw_d2s_weight ,
                    "raw_stable_to_detail":raw_s2d_weight ,
                    "raw_suppress":raw_suppress_weight ,
                    "detail_to_stable":d2s_weight .detach ()*0.0 ,
                    "stable_to_detail":s2d_weight .detach ()*0.0 ,
                    "suppress":torch .ones_like (suppress_weight ),
                    "trigger":trigger .detach (),
                    "trigger_rate":trigger_rate .detach (),
                    "detail_to_stable_rate":self .scalar_map (0.0 ,trigger ),
                    "stable_to_detail_rate":self .scalar_map (0.0 ,trigger ),
                    "suppress_rate":self .scalar_map (1.0 ,trigger ),
                    "hard_skip":self .scalar_map (1.0 ,trigger ),
                    "residual_calibration_enabled":self .scalar_map (0.0 ,trigger ),
                    "mgu_enabled":self .scalar_map (0.0 ,trigger ),
                    "mgu_mix_rate":self .scalar_map (0.0 ,trigger ),
                    "mgu_update_scale":self .scalar_map (0.0 ,trigger ),
                    "detail_edge":detail_edge ,
                    "stable_edge":stable_edge ,
                    "conflict":conflict ,
                    "agreement":agreement .detach ()*0.0 ,
                    "detail_reliability":detail_reliability .detach ()*0.0 ,
                    "stable_reliability":stable_reliability .detach ()*0.0 ,
                    "detail_variance":detail_variance .detach ()*0.0 ,
                    "stable_variance":stable_variance .detach ()*0.0 ,
                    "reliability_gap":self .scalar_map (0.0 ,trigger ),
                    "bag_enabled":self .scalar_map (1.0 if self .use_bag_boundary_prior else 0.0 ,trigger ),
                    "bag_boundary_rate":bag_boundary_prior .mean ().detach (),
                    "bag_effective_rate":bag_effective_prior .mean ().detach (),
                    "bag_scale":bag_scale .detach (),
                    "progressive_reliability_enabled":self .scalar_map (
                    1.0 if self .use_progressive_reliability else 0.0 ,
                    trigger ,
                    ),
                    "topo_enabled":self .scalar_map (1.0 if topo is not None else 0.0 ,trigger ),
                    }
                    if self .use_bag_boundary_prior :
                        stats ["bag_boundary_prior"]=bag_boundary_prior .detach ()
                    if topo is not None :
                        stats .update (
                        {
                        "topo_line":topo ["line"].detach ()*0.0 ,
                        "topo_endpoint":topo ["endpoint"].detach ()*0.0 ,
                        "topo_gap":topo ["gap"].detach ()*0.0 ,
                        "topo_agreement":topo ["agreement"].detach ()*0.0 ,
                        "topo_conflict":topo ["conflict"].detach ()*0.0 ,
                        "topo_line_rate":self .scalar_map (0.0 ,trigger ),
                        "topo_endpoint_rate":self .scalar_map (0.0 ,trigger ),
                        "topo_gap_rate":self .scalar_map (0.0 ,trigger ),
                        "topo_agreement_rate":self .scalar_map (0.0 ,trigger ),
                        "topo_conflict_rate":self .scalar_map (0.0 ,trigger ),
                        }
                        )
                    return detail_feat ,stable_feat ,stats 
                return detail_feat ,stable_feat 
            d2s_weight =d2s_weight *trigger 
            s2d_weight =s2d_weight *trigger 
        else :
            trigger_rate =transfer_weight .mean ()

        gates =self .channel_gate (cues )
        d2s_gate ,s2d_gate =gates .chunk (2 ,dim =1 )
        scale =torch .sigmoid (self .scale )
        stable_source =self .detail_update (detail_residual )*detail_reliability 
        detail_source =self .stable_update (stable_residual )*stable_reliability 
        stable_update =scale *d2s_weight *d2s_gate *stable_source 
        detail_update =scale *s2d_weight *s2d_gate *detail_source 

        stable_candidate =stable_feat +stable_update 
        detail_candidate =detail_feat +detail_update 

        if self .use_residual_calibration :
            stable_out ,stable_dsrc_matrix =self .dsrc_stable (
            stable_feat ,
            stable_candidate ,
            return_matrix =True ,
            )
            detail_out ,detail_dsrc_matrix =self .dsrc_detail (
            detail_feat ,
            detail_candidate ,
            return_matrix =True ,
            )
        else :
            stable_out =stable_candidate 
            detail_out =detail_candidate 
            stable_dsrc_matrix =None 
            detail_dsrc_matrix =None 

        if return_maps :
            stats ={
            "raw_detail_to_stable":raw_d2s_weight ,
            "raw_stable_to_detail":raw_s2d_weight ,
            "raw_suppress":raw_suppress_weight ,
            "detail_to_stable":d2s_weight ,
            "stable_to_detail":s2d_weight ,
            "suppress":suppress_weight ,
            "trigger":trigger ,
            "trigger_rate":trigger_rate ,
            "detail_to_stable_rate":d2s_weight .mean (),
            "stable_to_detail_rate":s2d_weight .mean (),
            "suppress_rate":suppress_weight .mean (),
            "hard_skip":self .scalar_map (0.0 ,trigger ),
            "residual_calibration_enabled":self .scalar_map (1.0 if self .use_residual_calibration else 0.0 ,trigger ),
            "mgu_enabled":self .scalar_map (1.0 if self .use_mgu_update else 0.0 ,trigger ),
            "mgu_mix_rate":self .mgu_stat ("last_mix_rate",trigger ),
            "mgu_update_scale":self .mgu_stat ("last_update_scale",trigger ),
            "detail_edge":detail_edge ,
            "stable_edge":stable_edge ,
            "conflict":conflict ,
            "agreement":agreement ,
            "detail_reliability":detail_reliability ,
            "stable_reliability":stable_reliability ,
            "detail_variance":detail_variance ,
            "stable_variance":stable_variance ,
            "reliability_gap":reliability_gap .mean (),
            "bag_enabled":self .scalar_map (1.0 if self .use_bag_boundary_prior else 0.0 ,trigger ),
            "bag_boundary_rate":bag_boundary_prior .mean (),
            "bag_effective_rate":bag_effective_prior .mean (),
            "bag_scale":bag_scale ,
            "progressive_reliability_enabled":self .scalar_map (
            1.0 if self .use_progressive_reliability else 0.0 ,
            trigger ,
            ),
            "topo_enabled":self .scalar_map (1.0 if topo is not None else 0.0 ,trigger ),
            }
            if self .use_bag_boundary_prior :
                stats ["bag_boundary_prior"]=bag_boundary_prior 
            if topo is not None :
                stats .update (
                {
                "topo_line":topo ["line"],
                "topo_endpoint":topo ["endpoint"],
                "topo_gap":topo ["gap"],
                "topo_agreement":topo ["agreement"],
                "topo_conflict":topo ["conflict"],
                "topo_line_rate":topo ["line"].mean (),
                "topo_endpoint_rate":topo ["endpoint"].mean (),
                "topo_gap_rate":topo ["gap"].mean (),
                "topo_agreement_rate":topo ["agreement"].mean (),
                "topo_conflict_rate":topo ["conflict"].mean (),
                }
                )
            if self .use_residual_calibration :
                stats .update (
                {
                "residual_calibration_detail_identity":detail_dsrc_matrix [0 ,0 ].detach (),
                "residual_calibration_detail_candidate":detail_dsrc_matrix [0 ,1 ].detach (),
                "residual_calibration_stable_identity":stable_dsrc_matrix [0 ,0 ].detach (),
                "residual_calibration_stable_candidate":stable_dsrc_matrix [0 ,1 ].detach (),
                }
                )
            return detail_out ,stable_out ,stats 
        return detail_out ,stable_out 


class SingleModalUNet (nn .Module ):
    """Single-branch U-Net baseline that consumes either RGB or IR from the 6-channel sample."""

    def __init__ (
    self ,
    input_mode ="rgb",
    channels =(24 ,48 ,96 ,192 ),
    bottleneck_channels =384 ,
    dropout =0.1 ,
    use_fit_conv =False ,
    use_dynamic_sample =False ,
    fit_conv_points =5 ,
    dysample_groups =4 ,
    use_directional_fit_conv =False ,
    use_reparam =False ,
    deploy_reparam =False ,
    conv_type =None ,
    ):
        super ().__init__ ()
        if input_mode not in ["rgb","ir"]:
            raise ValueError ("SingleModalUNet input_mode must be 'rgb' or 'ir', got %s"%input_mode )

        c1 ,c2 ,c3 ,c4 =channels 
        self .input_mode =input_mode 
        self .pool =nn .MaxPool2d (2 ,2 )
        encoder_kwargs ={
        "use_fit_conv":use_fit_conv ,
        "fit_conv_points":fit_conv_points ,
        "directional_fit_conv":use_directional_fit_conv ,
        "use_reparam":use_reparam ,
        "deploy_reparam":deploy_reparam ,
        }
        conv_type =conv_type or "auto"

        self .enc1 =make_encoder_block (3 ,c1 ,conv_type ,**encoder_kwargs )
        self .enc2 =make_encoder_block (c1 ,c2 ,conv_type ,**encoder_kwargs )
        self .enc3 =make_encoder_block (c2 ,c3 ,conv_type ,**encoder_kwargs )
        self .enc4 =make_encoder_block (c3 ,c4 ,conv_type ,**encoder_kwargs )
        self .bottleneck =ConvBottleneck (c4 ,bottleneck_channels ,use_reparam ,deploy_reparam )

        def up_block (in_channels ,skip_channels ,out_channels ):
            if use_dynamic_sample :
                return DynamicSampleUpBlock (
                in_channels ,
                skip_channels ,
                out_channels ,
                dysample_groups ,
                use_reparam ,
                deploy_reparam ,
                )
            return BilinearUpBlock (in_channels ,skip_channels ,out_channels ,use_reparam ,deploy_reparam )

        self .dec4 =up_block (bottleneck_channels ,c4 ,c4 )
        self .dec3 =up_block (c4 ,c3 ,c3 )
        self .dec2 =up_block (c3 ,c2 ,c2 )
        self .dec1 =up_block (c2 ,c1 ,c1 )
        self .dropout =nn .Dropout2d (dropout )if dropout >0 else nn .Identity ()
        self .mask_head =nn .Conv2d (c1 ,1 ,1 )
        self .model_name ="SingleModalUNet"
        extras =[]
        if use_fit_conv :
            extras .append ("FiTConv")
        if use_directional_fit_conv :
            extras .append ("Directional")
        if use_dynamic_sample :
            extras .append ("DynamicSample")
        if use_reparam :
            extras .append ("Reparam")
        self .variant ="%s_%s"%(input_mode .upper (),"+".join (extras )if extras else "Plain")

    def select_input (self ,x ):
        if self .input_mode =="rgb":
            return x [:,:3 ]
        return x [:,3 :6 ]

    def forward (self ,x ,return_aux =False ):
        x =self .select_input (x )
        e1 =self .enc1 (x )
        e2 =self .enc2 (self .pool (e1 ))
        e3 =self .enc3 (self .pool (e2 ))
        e4 =self .enc4 (self .pool (e3 ))
        b =self .bottleneck (self .pool (e4 ))
        y =self .dec4 (b ,e4 )
        y =self .dec3 (y ,e3 )
        y =self .dec2 (y ,e2 )
        y =self .dec1 (y ,e1 )
        logits =self .mask_head (self .dropout (y ))
        if not return_aux :
            return logits 
        return {"logits":logits ,"variant":self .variant }

    def switch_to_deploy (self ):
        for module in self .modules ():
            if isinstance (module ,ACRepConvBNAct ):
                module .switch_to_deploy ()
        return self 


class STMBDetailToStable (nn .Module ):
    """
    STMB 方向：detail -> stable。

    mode:
      plain        普通门控
      edge         边缘提示门控
      uncertainty  可靠性/不确定性感知门控
      reliability  非对称可靠性门控
      barrier      控制 barrier 思想：抑制增加跨模态冲突的更新
      event        事件触发：只有冲突或边缘提示足够强时才明显更新
    """

    def __init__ (
    self ,
    src_channels ,
    tgt_channels ,
    mode ="plain",
    use_gate_descriptor =False ,
    gate_descriptor_channels =4 ,
    gate_descriptor_freq_size =8 ,
    use_reparam =False ,
    deploy_reparam =False ,
    detail_conv_type =None ,
    stable_conv_type =None ,
    use_seam_suppression =False ,
    use_cmo_bridge =False ,
    cmo_max_offset =2.0 ,
    ):
        super ().__init__ ()
        self .mode =mode 
        self .source_proj =ConvBNAct (src_channels ,tgt_channels ,1 )
        self .gate_descriptor =(
        SpatialFrequencyGateDescriptor (gate_descriptor_channels ,gate_descriptor_freq_size )
        if use_gate_descriptor 
        else None 
        )

        extra =0 
        if mode in ["edge","barrier"]:
            extra =1 
        if mode in ["uncertainty","event"]:
            extra =2 
        if mode =="reliability":
            extra =3 
        if self .gate_descriptor is not None :
            extra +=gate_descriptor_channels 

        self .gate =nn .Sequential (
        ConvBNAct (
        tgt_channels *2 +extra ,
        tgt_channels ,
        3 ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        nn .Conv2d (tgt_channels ,tgt_channels ,1 ),
        nn .Sigmoid (),
        )
        self .update =nn .Sequential (
        ConvBNAct (tgt_channels ,tgt_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        ConvBNAct (tgt_channels ,tgt_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        )
        scale_init =-1.5 if mode in ["uncertainty","reliability","barrier","event"]else 0.5 
        self .scale =nn .Parameter (torch .tensor (scale_init ))

        self .uncertainty_head =None 
        if mode =="uncertainty":
            self .uncertainty_head =nn .Sequential (
            ConvBNAct (tgt_channels *2 ,tgt_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
            nn .Conv2d (tgt_channels ,2 ,1 ),
            nn .Sigmoid (),
            )

        self .barrier_bias =nn .Parameter (torch .tensor (0.0 ))if mode =="barrier"else None 
        self .event_threshold =nn .Parameter (torch .tensor (-0.25 ))if mode =="event"else None 

    def edge_hint (self ,x ):
        local_mean =F .avg_pool2d (x ,kernel_size =3 ,stride =1 ,padding =1 )
        return (x -local_mean ).abs ().mean (dim =1 ,keepdim =True )

    def semantic_hint (self ,x ):
        energy =x .abs ().mean (dim =1 ,keepdim =True )
        context =F .avg_pool2d (energy ,kernel_size =5 ,stride =1 ,padding =2 )
        return 0.5 *energy +0.5 *context 

    def conflict_hint (self ,source ,target ):
        return (source -target ).abs ().mean (dim =1 ,keepdim =True )

    @staticmethod 
    def normalize_hint (x ):
        scale =x .detach ().mean (dim =(2 ,3 ),keepdim =True ).clamp_min (1e-6 )
        return x /scale 

    def forward (self ,detail_feat ,stable_feat ):
        detail =self .source_proj (detail_feat )
        if detail .shape [-2 :]!=stable_feat .shape [-2 :]:
            detail =F .interpolate (detail ,size =stable_feat .shape [-2 :],mode ="bilinear",align_corners =False )

        hints =[]
        residual_weight =1.0 

        if self .mode =="edge":
            hints .append (self .edge_hint (detail ))

        if self .mode =="uncertainty":
            uncertainty =self .uncertainty_head (torch .cat ([detail ,stable_feat ],dim =1 ))
            detail_reliability =1.0 -uncertainty [:,0 :1 ]
            stable_uncertainty =uncertainty [:,1 :2 ]
            hints .append (detail_reliability )
            hints .append (self .conflict_hint (detail ,stable_feat ))
            residual_weight =detail_reliability *(0.5 +0.5 *stable_uncertainty )

        if self .mode =="reliability":
            semantic =self .normalize_hint (self .semantic_hint (detail ))
            conflict =self .normalize_hint (self .conflict_hint (detail ,stable_feat ))
            reliability =torch .sigmoid (semantic -1.25 *conflict )
            hints .append (semantic )
            hints .append (conflict )
            hints .append (reliability )
            residual_weight =reliability 

        if self .mode =="barrier":
            hints .append (self .conflict_hint (detail ,stable_feat ))

        if self .mode =="event":
            conflict =self .conflict_hint (detail ,stable_feat )
            trigger_score =conflict +self .edge_hint (detail )
            trigger =torch .sigmoid (8.0 *(trigger_score -F .softplus (self .event_threshold )))
            hints .append (conflict )
            hints .append (trigger )
            residual_weight =trigger 

        if self .gate_descriptor is not None :
            hints .append (self .gate_descriptor (detail ,stable_feat ))

        gate_input =torch .cat ([detail ,stable_feat ]+hints ,dim =1 )
        update =self .gate (gate_input )*self .update (detail )

        if self .mode =="barrier":
            before =self .conflict_hint (detail ,stable_feat )
            after =self .conflict_hint (detail ,stable_feat +update )
            residual_weight =torch .sigmoid (self .barrier_bias +before -after )

        return stable_feat +torch .sigmoid (self .scale )*residual_weight *update 


class TVRBStableToDetail (nn .Module ):
    """
    TVRB 方向：stable -> detail。
    稳定模态只负责补偿细节分支的边界/连通性，不反过来抹掉 detail 分支。
    """

    def __init__ (
    self ,
    src_channels ,
    tgt_channels ,
    mode ="plain",
    use_fit_conv =False ,
    fit_conv_points =5 ,
    directional_fit_conv =False ,
    use_gate_descriptor =False ,
    gate_descriptor_channels =4 ,
    gate_descriptor_freq_size =8 ,
    use_reparam =False ,
    deploy_reparam =False ,
    detail_conv_type =None ,
    stable_conv_type =None ,
    use_seam_suppression =False ,
    use_cmo_bridge =False ,
    cmo_max_offset =2.0 ,
    use_fourier_boundary_stmb =False ,
    fourier_boundary_freq_size =16 ,
    use_evidence_routing =False ,
    ):
        super ().__init__ ()
        self .mode =mode 
        self .source_proj =ConvBNAct (src_channels ,tgt_channels ,1 )
        self .gate_descriptor =(
        SpatialFrequencyGateDescriptor (gate_descriptor_channels ,gate_descriptor_freq_size )
        if use_gate_descriptor 
        else None 
        )

        extra =0 
        if mode in ["stability","barrier"]:
            extra =1 
        if mode in ["uncertainty","event"]:
            extra =2 
        if mode =="reliability":
            extra =3 
        if self .gate_descriptor is not None :
            extra +=gate_descriptor_channels 

        self .edge_update =nn .Sequential (
        ConvBNAct (tgt_channels ,tgt_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        ConvBNAct (tgt_channels ,tgt_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        )
        self .edge_refine =(
        FiTConv2d (
        tgt_channels ,
        tgt_channels ,
        num_points =fit_conv_points ,
        groups =tgt_channels ,
        act =True ,
        direction_adaptive =directional_fit_conv ,
        )
        if use_fit_conv 
        else nn .Identity ()
        )
        self .gate =nn .Sequential (
        ConvBNAct (
        tgt_channels *2 +extra ,
        tgt_channels ,
        3 ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        nn .Conv2d (tgt_channels ,tgt_channels ,1 ),
        nn .Sigmoid (),
        )
        scale_init =-1.5 if mode in ["uncertainty","reliability","barrier","event"]else 0.5 
        self .scale =nn .Parameter (torch .tensor (scale_init ))

        self .uncertainty_head =None 
        if mode =="uncertainty":
            self .uncertainty_head =nn .Sequential (
            ConvBNAct (tgt_channels *2 ,tgt_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
            nn .Conv2d (tgt_channels ,2 ,1 ),
            nn .Sigmoid (),
            )

        self .barrier_bias =nn .Parameter (torch .tensor (0.0 ))if mode =="barrier"else None 
        self .event_threshold =nn .Parameter (torch .tensor (-0.25 ))if mode =="event"else None 

    def stability_hint (self ,x ):
        smooth =F .avg_pool2d (x ,kernel_size =5 ,stride =1 ,padding =2 )
        return smooth .abs ().mean (dim =1 ,keepdim =True )

    def thermal_edge_hint (self ,local_delta ):
        return local_delta .abs ().mean (dim =1 ,keepdim =True )

    def conflict_hint (self ,source ,target ):
        return (source -target ).abs ().mean (dim =1 ,keepdim =True )

    @staticmethod 
    def normalize_hint (x ):
        scale =x .detach ().mean (dim =(2 ,3 ),keepdim =True ).clamp_min (1e-6 )
        return x /scale 

    def forward (self ,stable_feat ,detail_feat ):
        stable =self .source_proj (stable_feat )
        if stable .shape [-2 :]!=detail_feat .shape [-2 :]:
            stable =F .interpolate (stable ,size =detail_feat .shape [-2 :],mode ="bilinear",align_corners =False )

        local_delta =stable -F .avg_pool2d (stable ,kernel_size =3 ,stride =1 ,padding =1 )
        hints =[]
        residual_weight =1.0 

        if self .mode =="stability":
            hints .append (self .stability_hint (stable ))

        if self .mode =="uncertainty":
            uncertainty =self .uncertainty_head (torch .cat ([stable ,detail_feat ],dim =1 ))
            stable_reliability =1.0 -uncertainty [:,0 :1 ]
            detail_uncertainty =uncertainty [:,1 :2 ]
            hints .append (stable_reliability )
            hints .append (self .conflict_hint (stable ,detail_feat ))
            residual_weight =stable_reliability *(0.5 +0.5 *detail_uncertainty )

        if self .mode =="reliability":
            stability =self .normalize_hint (self .thermal_edge_hint (local_delta ))
            conflict =self .normalize_hint (self .conflict_hint (stable ,detail_feat ))
            reliability =torch .sigmoid (stability -1.25 *conflict )
            hints .append (stability )
            hints .append (conflict )
            hints .append (reliability )
            residual_weight =reliability 

        if self .mode =="barrier":
            hints .append (self .conflict_hint (stable ,detail_feat ))

        if self .mode =="event":
            conflict =self .conflict_hint (stable ,detail_feat )
            trigger_score =conflict +self .stability_hint (stable )
            trigger =torch .sigmoid (8.0 *(trigger_score -F .softplus (self .event_threshold )))
            hints .append (conflict )
            hints .append (trigger )
            residual_weight =trigger 

        if self .gate_descriptor is not None :
            hints .append (self .gate_descriptor (stable ,detail_feat ))

        gate_input =torch .cat ([stable ,detail_feat ]+hints ,dim =1 )
        update =self .gate (gate_input )*self .edge_refine (self .edge_update (local_delta ))

        if self .mode =="barrier":
            before =self .conflict_hint (stable ,detail_feat )
            after =self .conflict_hint (stable ,detail_feat +update )
            residual_weight =torch .sigmoid (self .barrier_bias +before -after )

        return detail_feat +torch .sigmoid (self .scale )*residual_weight *update 


class ProbabilityConflictCue (nn .Module ):
    """Probability-simplex conflict cues for final fusion, without mask transport."""

    def __init__ (self ,local_kernel =5 ,eps =1e-6 ):
        super ().__init__ ()
        self .local_kernel =int (local_kernel )
        self .eps =float (eps )

    def safe_prob (self ,prob ):
        return prob .clamp (self .eps ,1.0 -self .eps )

    def kl_bernoulli (self ,p ,q ):
        p =self .safe_prob (p )
        q =self .safe_prob (q )
        return p *(torch .log (p )-torch .log (q ))+(1.0 -p )*(torch .log (1.0 -p )-torch .log (1.0 -q ))

    def bernoulli_info_geometry (self ,detail_prob ,stable_prob ):
        p =self .safe_prob (detail_prob )
        q =self .safe_prob (stable_prob )
        m =self .safe_prob (0.5 *(p +q ))
        js_div =0.5 *self .kl_bernoulli (p ,m )+0.5 *self .kl_bernoulli (q ,m )
        js_div =js_div .clamp_min (0.0 )
        affinity =torch .sqrt ((p *q ).clamp_min (self .eps ))+torch .sqrt (
        ((1.0 -p )*(1.0 -q )).clamp_min (self .eps )
        )
        hellinger_sq =(1.0 -affinity ).clamp_min (0.0 )
        hellinger =torch .sqrt (hellinger_sq +self .eps )-math .sqrt (self .eps )
        return js_div ,hellinger 

    @staticmethod 
    def binary_boundary (prob ):
        dilated =F .max_pool2d (prob ,kernel_size =3 ,stride =1 ,padding =1 )
        eroded =-F .max_pool2d (-prob ,kernel_size =3 ,stride =1 ,padding =1 )
        return (dilated -eroded ).clamp (0.0 ,1.0 )

    def normalize_map (self ,x ):
        scale =x .detach ().mean (dim =(2 ,3 ),keepdim =True ).clamp_min (self .eps )
        return x /scale 

    def local_distribution (self ,prob ):
        kernel =max (1 ,self .local_kernel )
        if kernel %2 ==0 :
            kernel +=1 
        padding =kernel //2 
        return F .avg_pool2d (prob ,kernel_size =kernel ,stride =1 ,padding =padding )

    def forward (self ,detail_logits ,stable_logits ,size ):
        detail_prob =torch .sigmoid (detail_logits )
        stable_prob =torch .sigmoid (stable_logits )
        if detail_prob .shape [-2 :]!=size :
            detail_prob =F .interpolate (detail_prob ,size =size ,mode ="bilinear",align_corners =False )
        if stable_prob .shape [-2 :]!=size :
            stable_prob =F .interpolate (stable_prob ,size =size ,mode ="bilinear",align_corners =False )

        detail_local =self .local_distribution (detail_prob )
        stable_local =self .local_distribution (stable_prob )
        js_div ,hellinger =self .bernoulli_info_geometry (detail_local ,stable_local )
        boundary_disagreement =(self .binary_boundary (detail_prob )-self .binary_boundary (stable_prob )).abs ()
        return torch .cat (
        [
        self .normalize_map (js_div ),
        self .normalize_map (hellinger ),
        self .normalize_map (boundary_disagreement ),
        ],
        dim =1 ,
        )


class LightContextPyramid (nn .Module ):
    """Small pooling pyramid used inside the final fusion head."""

    def __init__ (self ,channels ,use_reparam =False ,deploy_reparam =False ):
        super ().__init__ ()
        self .out =ConvBNAct (channels *4 ,channels ,1 ,use_reparam =use_reparam ,deploy =deploy_reparam )

    def forward (self ,x ):
        return self .out (
        torch .cat (
        [
        x ,
        F .avg_pool2d (x ,kernel_size =3 ,stride =1 ,padding =1 ),
        F .avg_pool2d (x ,kernel_size =5 ,stride =1 ,padding =2 ),
        F .avg_pool2d (x ,kernel_size =7 ,stride =1 ,padding =3 ),
        ],
        dim =1 ,
        )
        )


class FeatureFusionHead (nn .Module ):
    """Final RGB/IR decoder feature fusion block."""

    def __init__ (
    self ,
    channels ,
    out_channels =1 ,
    extra_channels =0 ,
    use_reparam =False ,
    deploy_reparam =False ,
    ):
        super ().__init__ ()
        self .extra_channels =max (0 ,int (extra_channels ))
        in_channels =channels *2 +self .extra_channels 
        gate_channels =channels *3 +self .extra_channels 
        self .mix =ConvBNAct (in_channels ,channels ,1 ,use_reparam =use_reparam ,deploy =deploy_reparam )
        self .context =LightContextPyramid (channels ,use_reparam =use_reparam ,deploy_reparam =deploy_reparam )
        self .modality_gate =nn .Sequential (
        ConvBNAct (gate_channels ,channels ,1 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        nn .Conv2d (channels ,2 ,1 ),
        )
        self .refine =nn .Sequential (
        ConvBNAct (channels *2 ,channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        ConvBNAct (channels ,channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        nn .Conv2d (channels ,out_channels ,1 ),
        )

    def forward (self ,detail_feat ,stable_feat ,extra_cues =None ):
        features =[detail_feat ,stable_feat ]
        gate_features =[detail_feat ,stable_feat ,(detail_feat -stable_feat ).abs ()]
        if self .extra_channels >0 :
            if extra_cues is None :
                raise ValueError ("FeatureFusionHead with extra_channels > 0 requires extra cues.")
            features .append (extra_cues )
            gate_features .append (extra_cues )

        mixed =self .mix (torch .cat (features ,dim =1 ))
        context =self .context (mixed )
        weights =torch .softmax (self .modality_gate (torch .cat (gate_features ,dim =1 )),dim =1 )
        attended =weights [:,0 :1 ]*detail_feat +weights [:,1 :2 ]*stable_feat 
        return self .refine (torch .cat ([attended ,context ],dim =1 ))


class ConflictGuidedFusionHead (nn .Module ):
    """Information-geometric conflict-aware fusion on mask probabilities."""

    def __init__ (
    self ,
    channels ,
    out_channels =1 ,
    cue_channels =8 ,
    cue_weight =1.0 ,
    local_kernel =5 ,
    use_reparam =False ,
    deploy_reparam =False ,
    ):
        super ().__init__ ()
        self .cue_weight =float (cue_weight )
        self .cue =ProbabilityConflictCue (local_kernel =local_kernel )
        self .cue_proj =ConvBNAct (3 ,cue_channels ,1 ,use_reparam =use_reparam ,deploy =deploy_reparam )
        self .fusion =FeatureFusionHead (
        channels ,
        out_channels ,
        extra_channels =cue_channels ,
        use_reparam =use_reparam ,
        deploy_reparam =deploy_reparam ,
        )

    def make_cues (self ,detail_logits ,stable_logits ,size ):
        cues =self .cue (detail_logits ,stable_logits ,size )
        return self .cue_proj (cues )*self .cue_weight 

    def forward_with_cues (self ,detail_feat ,stable_feat ,detail_logits ,stable_logits ):
        cues =self .make_cues (detail_logits ,stable_logits ,detail_feat .shape [-2 :])
        logits =self .fusion (detail_feat ,stable_feat ,cues )
        return logits ,cues 

    def forward (self ,detail_feat ,stable_feat ,detail_logits =None ,stable_logits =None ):
        if detail_logits is None or stable_logits is None :
            raise ValueError ("ConflictGuidedFusionHead requires detail_logits and stable_logits.")
        cues =self .make_cues (detail_logits ,stable_logits ,detail_feat .shape [-2 :])
        return self .fusion (detail_feat ,stable_feat ,cues )


class DualModalRefineHead (nn .Module ):
    """Lightweight multi-level residual refinement head for dual-modal decoding."""

    def __init__ (
    self ,
    level_channels ,
    mid_dim =8 ,
    cue_channels =0 ,
    out_channels =1 ,
    use_reparam =False ,
    deploy_reparam =False ,
    ):
        super ().__init__ ()
        c1 ,c2 ,c3 ,c4 =[int (v )for v in level_channels ]
        mid_dim =max (1 ,int (mid_dim ))
        self .cue_channels =max (0 ,int (cue_channels ))

        self .proj1 =ConvBNAct (c1 *3 +self .cue_channels ,mid_dim ,1 ,use_reparam =use_reparam ,deploy =deploy_reparam )
        self .proj2 =ConvBNAct (c2 *3 ,mid_dim ,1 ,use_reparam =use_reparam ,deploy =deploy_reparam )
        self .proj3 =ConvBNAct (c3 *3 ,mid_dim ,1 ,use_reparam =use_reparam ,deploy =deploy_reparam )
        self .proj4 =ConvBNAct (c4 *3 ,mid_dim ,1 ,use_reparam =use_reparam ,deploy =deploy_reparam )

        attn_in =mid_dim +self .cue_channels 
        self .spatial_attn =nn .Sequential (
        ConvBNAct (attn_in ,mid_dim ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        nn .Conv2d (mid_dim ,1 ,1 ),
        nn .Sigmoid (),
        )

        fuse_in =mid_dim *4 +self .cue_channels 
        self .fuse =nn .Sequential (
        ConvBNAct (fuse_in ,mid_dim *2 ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        ConvBNAct (mid_dim *2 ,mid_dim ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        nn .Conv2d (mid_dim ,out_channels ,1 ),
        )

    @staticmethod 
    def pair_features (detail ,stable ):
        return torch .cat ([detail ,stable ,(detail -stable ).abs ()],dim =1 )

    def _resize_like (self ,x ,size ):
        if x .shape [-2 :]==size :
            return x 
        return F .interpolate (x ,size =size ,mode ="bilinear",align_corners =False )

    def forward (self ,detail_levels ,stable_levels ,cues =None ):
        size =detail_levels [0 ].shape [-2 :]
        cue_map =None 
        if self .cue_channels >0 :
            if cues is None :
                cue_map =detail_levels [0 ].new_zeros (
                detail_levels [0 ].shape [0 ],
                self .cue_channels ,
                detail_levels [0 ].shape [-2 ],
                detail_levels [0 ].shape [-1 ],
                )
            else :
                cue_map =self ._resize_like (cues ,size )

        x1_input =self .pair_features (detail_levels [0 ],stable_levels [0 ])
        if cue_map is not None :
            x1_input =torch .cat ([x1_input ,cue_map ],dim =1 )
        x1 =self .proj1 (x1_input )

        x2 =self ._resize_like (self .proj2 (self .pair_features (detail_levels [1 ],stable_levels [1 ])),size )
        x3 =self ._resize_like (self .proj3 (self .pair_features (detail_levels [2 ],stable_levels [2 ])),size )
        x4 =self ._resize_like (self .proj4 (self .pair_features (detail_levels [3 ],stable_levels [3 ])),size )

        attn_input =x1 if cue_map is None else torch .cat ([x1 ,cue_map ],dim =1 )
        attn =self .spatial_attn (attn_input )
        x2 =x2 *attn 
        x3 =x3 *attn 
        x4 =x4 *attn 

        fuse_inputs =[x1 ,x2 ,x3 ,x4 ]
        if cue_map is not None :
            fuse_inputs .append (cue_map )
        return self .fuse (torch .cat (fuse_inputs ,dim =1 ))


FusionHead =FeatureFusionHead 


class CrackLayerRefineBlock (nn .Module ):
    """Crack-guided high-to-low refinement inside each modal branch."""

    def __init__ (
    self ,
    high_channels ,
    low_channels ,
    mid_ratio =0.5 ,
    scale_init =-3.0 ,
    gate_bias =-1.0 ,
    detail_gate_weight =1.0 ,
    stable_gate_weight =1.0 ,
    mode ="legacy",
    gap_weight =0.6 ,
    semantic_detach =True ,
    straight_suppress_weight =0.35 ,
    max_scale =None ,
    use_reparam =False ,
    deploy_reparam =False ,
    line_kernel_size =5 ,
    eps =1e-6 ,
    ):
        super ().__init__ ()
        self .eps =float (eps )
        self .detail_gate_weight =float (detail_gate_weight )
        self .stable_gate_weight =float (stable_gate_weight )
        self .mode =str (mode or "legacy").lower ()
        if self .mode not in {"legacy","semantic_gap"}:
            raise ValueError ("Unsupported crack layer refinement mode '%s'."%self .mode )
        self .gap_weight =float (gap_weight )
        self .semantic_detach =bool (semantic_detach )
        self .straight_suppress_weight =float (straight_suppress_weight )
        self .max_scale =None if max_scale is None else float (max_scale )
        mid_channels =max (8 ,int (round (float (low_channels )*float (mid_ratio ))))
        line_kernel_size =max (3 ,int (line_kernel_size ))
        if line_kernel_size %2 ==0 :
            line_kernel_size +=1 
        center =line_kernel_size //2 
        kernels =torch .zeros (4 ,1 ,line_kernel_size ,line_kernel_size )
        kernels [0 ,0 ,center ,:]=1.0 
        kernels [1 ,0 ,:,center ]=1.0 
        for idx in range (line_kernel_size ):
            kernels [2 ,0 ,idx ,idx ]=1.0 
            kernels [3 ,0 ,idx ,line_kernel_size -1 -idx ]=1.0 
        kernels =kernels /kernels .sum (dim =(2 ,3 ),keepdim =True ).clamp_min (self .eps )
        self .register_buffer ("line_kernels",kernels )

        self .detail_high =ConvBNAct (high_channels ,low_channels ,1 ,use_reparam =use_reparam ,deploy =deploy_reparam )
        self .stable_high =ConvBNAct (high_channels ,low_channels ,1 ,use_reparam =use_reparam ,deploy =deploy_reparam )
        cue_channels =4 if self .mode =="legacy"else 8 
        branch_in =low_channels *2 +cue_channels 
        self .detail_candidate =nn .Sequential (
        ConvBNAct (branch_in ,mid_channels ,1 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        ConvBNAct (mid_channels ,low_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        nn .Conv2d (low_channels ,low_channels ,1 ),
        )
        self .stable_candidate =nn .Sequential (
        ConvBNAct (branch_in ,mid_channels ,1 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        ConvBNAct (mid_channels ,low_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        nn .Conv2d (low_channels ,low_channels ,1 ),
        )
        self .spatial_gate =nn .Sequential (
        ConvBNAct (cue_channels ,mid_channels ,1 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
        nn .Conv2d (mid_channels ,2 ,1 ),
        )
        self .detail_channel_gate =self .make_channel_gate (branch_in ,low_channels ,mid_channels )
        self .stable_channel_gate =self .make_channel_gate (branch_in ,low_channels ,mid_channels )
        if self .mode =="semantic_gap":
            self .semantic_prior =nn .Sequential (
            ConvBNAct (low_channels *3 ,mid_channels ,1 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
            ConvBNAct (mid_channels ,mid_channels ,3 ,use_reparam =use_reparam ,deploy =deploy_reparam ),
            nn .Conv2d (mid_channels ,1 ,1 ),
            )
            nn .init .zeros_ (self .semantic_prior [-1 ].weight )
            nn .init .zeros_ (self .semantic_prior [-1 ].bias )
        else :
            self .semantic_prior =None 
        self .scale =nn .Parameter (torch .tensor (float (scale_init )))
        nn .init .zeros_ (self .spatial_gate [-1 ].weight )
        nn .init .constant_ (self .spatial_gate [-1 ].bias ,float (gate_bias ))

    @staticmethod 
    def make_channel_gate (in_channels ,out_channels ,mid_channels ):
        return nn .Sequential (
        nn .AdaptiveAvgPool2d (1 ),
        nn .Conv2d (in_channels ,mid_channels ,1 ),
        nn .GELU (),
        nn .Conv2d (mid_channels ,out_channels ,1 ),
        nn .Sigmoid (),
        )

    @staticmethod 
    def boundary_residual (x ):
        return x -F .avg_pool2d (x ,kernel_size =3 ,stride =1 ,padding =1 )

    def normalize_map (self ,x ):
        scale =x .detach ().mean (dim =(2 ,3 ),keepdim =True ).clamp_min (self .eps )
        return (x /scale ).clamp (0.0 ,3.0 )/3.0 

    def edge_map (self ,x ):
        return self .normalize_map (self .boundary_residual (x ).abs ().mean (dim =1 ,keepdim =True ))

    def line_map (self ,x ):
        responses =F .conv2d (x ,self .line_kernels .to (dtype =x .dtype ),padding =self .line_kernels .shape [-1 ]//2 )
        return responses .amax (dim =1 ,keepdim =True ).clamp (0.0 ,1.0 )

    def straight_map (self ,x ):
        responses =F .conv2d (x ,self .line_kernels .to (dtype =x .dtype ),padding =self .line_kernels .shape [-1 ]//2 )
        return responses [:,0 :2 ].amax (dim =1 ,keepdim =True ).clamp (0.0 ,1.0 )

    def make_low_cues (self ,low_detail ,low_stable ):
        detail_edge =self .edge_map (low_detail )
        stable_edge =self .edge_map (low_stable )
        modal_diff =self .normalize_map ((low_detail -low_stable ).abs ().mean (dim =1 ,keepdim =True ))
        line =self .line_map (torch .maximum (detail_edge ,stable_edge ))
        crack_cue =torch .maximum (line ,0.5 *(detail_edge +stable_edge )).clamp (0.0 ,1.0 )
        return detail_edge ,stable_edge ,modal_diff ,crack_cue 

    def make_legacy_cues (self ,low_detail ,low_stable ):
        detail_edge ,stable_edge ,modal_diff ,crack_cue =self .make_low_cues (low_detail ,low_stable )
        return torch .cat ([detail_edge ,stable_edge ,modal_diff ,crack_cue ],dim =1 ),crack_cue 

    def semantic_map (self ,detail_context ,stable_context ):
        if self .semantic_prior is None :
            raise RuntimeError ("semantic_map called when semantic prior is disabled.")
        x =torch .cat ([detail_context ,stable_context ,(detail_context -stable_context ).abs ()],dim =1 )
        return torch .sigmoid (self .semantic_prior (x ))

    def make_semantic_gap_cues (self ,low_detail ,low_stable ,semantic_prob ):
        detail_edge ,stable_edge ,modal_diff ,low_crack_cue =self .make_low_cues (low_detail ,low_stable )
        edge_union =torch .maximum (detail_edge ,stable_edge )
        straight_suppress =self .straight_map (edge_union )
        near_crack =F .max_pool2d (low_crack_cue ,kernel_size =5 ,stride =1 ,padding =2 )
        gap_cue =(semantic_prob *(1.0 -low_crack_cue )*near_crack ).clamp (0.0 ,1.0 )
        cues =torch .cat (
        [
        detail_edge ,
        stable_edge ,
        modal_diff ,
        low_crack_cue ,
        semantic_prob ,
        gap_cue ,
        near_crack ,
        straight_suppress ,
        ],
        dim =1 ,
        )
        return cues ,low_crack_cue ,gap_cue ,near_crack ,straight_suppress 

    def effective_scale (self ):
        scale =torch .sigmoid (self .scale )
        if self .max_scale is not None and self .max_scale >0 :
            scale =scale .clamp (max =self .max_scale )
        return scale 

    def forward (self ,high_detail ,high_stable ,low_detail ,low_stable ,return_maps =False ):
        size =low_detail .shape [-2 :]
        detail_context =self .detail_high (F .interpolate (high_detail ,size =size ,mode ="bilinear",align_corners =False ))
        stable_context =self .stable_high (F .interpolate (high_stable ,size =size ,mode ="bilinear",align_corners =False ))
        semantic_prob =None 
        gap_cue =None 
        low_crack_cue =None 
        straight_suppress =None 

        if self .mode =="legacy":
            cues ,crack_cue =self .make_legacy_cues (low_detail ,low_stable )
            gate_logits =self .spatial_gate (cues )
            detail_spatial =torch .sigmoid (gate_logits [:,0 :1 ])*crack_cue 
            stable_spatial =torch .sigmoid (gate_logits [:,1 :2 ])*crack_cue 
        else :
            semantic_prob =self .semantic_map (detail_context ,stable_context )
            cues ,low_crack_cue ,gap_cue ,_near_crack ,straight_suppress =self .make_semantic_gap_cues (
            low_detail ,
            low_stable ,
            semantic_prob ,
            )
            semantic_allow =semantic_prob .detach ()if self .semantic_detach else semantic_prob 
            if self .straight_suppress_weight >0 :
                straight_factor =(
                1.0 -self .straight_suppress_weight *straight_suppress *(1.0 -semantic_allow )
                ).clamp (0.0 ,1.0 )
                semantic_allow =semantic_allow *straight_factor 
            active_cue =(low_crack_cue +self .gap_weight *gap_cue ).clamp (0.0 ,1.0 )
            crack_cue =active_cue *semantic_allow 
            gate_logits =self .spatial_gate (cues )
            detail_spatial =torch .sigmoid (gate_logits [:,0 :1 ])*crack_cue 
            stable_spatial =torch .sigmoid (gate_logits [:,1 :2 ])*crack_cue 

        detail_input =torch .cat ([low_detail ,detail_context ,cues ],dim =1 )
        stable_input =torch .cat ([low_stable ,stable_context ,cues ],dim =1 )
        detail_gate =self .detail_gate_weight *detail_spatial *self .detail_channel_gate (detail_input )
        stable_gate =self .stable_gate_weight *stable_spatial *self .stable_channel_gate (stable_input )
        scale =self .effective_scale ()

        detail_update =self .detail_candidate (detail_input )
        stable_update =self .stable_candidate (stable_input )
        detail_out =low_detail +scale *detail_gate *detail_update 
        stable_out =low_stable +scale *stable_gate *stable_update 

        if not return_maps :
            return detail_out ,stable_out 
        stats ={
        "layer_refine_detail_gate":detail_spatial .detach (),
        "layer_refine_stable_gate":stable_spatial .detach (),
        "layer_refine_crack_cue":crack_cue .detach (),
        "layer_refine_detail_rate":detail_spatial .detach ().mean (),
        "layer_refine_stable_rate":stable_spatial .detach ().mean (),
        "layer_refine_scale":scale .detach (),
        }
        if self .mode =="semantic_gap":
            stats .update (
            {
            "layer_refine_semantic_prob":semantic_prob .detach (),
            "layer_refine_gap_cue":gap_cue .detach (),
            "layer_refine_low_crack_cue":low_crack_cue .detach (),
            "layer_refine_straight_suppress":straight_suppress .detach (),
            "layer_refine_semantic_rate":semantic_prob .detach ().mean (),
            "layer_refine_gap_rate":gap_cue .detach ().mean (),
            "layer_refine_low_crack_rate":low_crack_cue .detach ().mean (),
            "layer_refine_straight_suppress_rate":straight_suppress .detach ().mean (),
            }
            )
        return detail_out ,stable_out ,stats 


class PresenceHead (nn .Module ):
    def __init__ (self ,in_channels ,hidden_channels ):
        super ().__init__ ()
        self .pool =nn .AdaptiveAvgPool2d (1 )
        self .fc =nn .Sequential (
        nn .Linear (in_channels ,hidden_channels ),
        nn .GELU (),
        nn .Linear (hidden_channels ,1 ),
        )

    def forward (self ,x ):
        return self .fc (self .pool (x ).flatten (1 ))


class IdentityBridge (nn .Module ):
    def forward (self ,source ,target ):
        return target 


class ResidualCalibrationGate (nn .Module ):
    """
    Lightweight doubly-stochastic residual calibration block.

    This is not full transport or full multi-stream mixing. It mixes two streams only:
      stream 0: identity feature x
      stream 1: residual candidate y = x + update

    The learnable 2x2 matrix is projected by Sinkhorn iterations to approximate
    a doubly-stochastic matrix. The output uses stream 0.

    Intended use:
      - stabilize cross-modal residual updates in AER
      - preserve identity path at initialization
      - avoid large multi-stream memory overhead
    """

    def __init__ (
    self ,
    sinkhorn_iters =4 ,
    identity_bias =1.5 ,
    eps =1e-6 ,
    ):
        super ().__init__ ()
        self .num_streams =2 
        self .sinkhorn_iters =int (sinkhorn_iters )
        self .eps =float (eps )

        logits =torch .zeros (2 ,2 )
        logits [0 ,0 ]=float (identity_bias )
        logits [1 ,1 ]=float (identity_bias )
        self .logits =nn .Parameter (logits )

    def sinkhorn_matrix (self ,dtype =None ,device =None ):
        logits =self .logits 
        if device is not None :
            logits =logits .to (device =device )

            # Do Sinkhorn in fp32 for AMP stability.
        z =logits .float ()
        p =torch .exp (z -z .max ()).clamp_min (self .eps )

        for _ in range (max (1 ,self .sinkhorn_iters )):
            p =p /p .sum (dim =1 ,keepdim =True ).clamp_min (self .eps )
            p =p /p .sum (dim =0 ,keepdim =True ).clamp_min (self .eps )

        if dtype is not None :
            p =p .to (dtype =dtype )
        return p 

    def forward (self ,x ,candidate ,return_matrix =False ):
        if x .shape !=candidate .shape :
            raise ValueError (
            "ResidualCalibrationGate requires x and candidate to have the same shape, "
            "got %s and %s"%(tuple (x .shape ),tuple (candidate .shape ))
            )

        p =self .sinkhorn_matrix (dtype =x .dtype ,device =x .device )

        # Equivalent to p[0,0] * x + p[0,1] * candidate because row sum is ~1.
        # Written in residual form to make the update constraint explicit.
        alpha =p [0 ,1 ]
        out =x +alpha *(candidate -x )

        if return_matrix :
            return out ,p 
        return out 


class AERModel (nn .Module ):
    """
    AER-ConvLite：普通卷积骨架 + 不对称双模态融合。

    输入约定：
      x[:, 0:3] 是 detail/fine 模态
      x[:, 3:6] 是 stable/context 模态
    """

    def __init__ (
    self ,
    channels =(24 ,48 ,96 ,192 ),
    bottleneck_channels =384 ,
    dropout =0.1 ,
    use_bridges =True ,
    bridge_mode ="plain",
    refiner_mode ="plain",
    fusion_mode ="late",
    conflict_cue_channels =8 ,
    conflict_cue_weight =1.0 ,
    conflict_local_kernel =5 ,
    use_fit_conv =False ,
    use_dynamic_sample =False ,
    fit_conv_points =5 ,
    dysample_groups =4 ,
    use_directional_fit_conv =False ,
    use_consistency_guided_fit_conv =False ,
    cg_fit_levels =None ,
    cg_agreement_channels =8 ,
    cg_agreement_local_kernel =5 ,
    cg_private_strengths =None ,
    cg_shared_strengths =None ,
    use_gate_descriptor =False ,
    gate_descriptor_channels =4 ,
    gate_descriptor_freq_size =8 ,
    use_reparam =False ,
    deploy_reparam =False ,
    detail_conv_type =None ,
    stable_conv_type =None ,
    use_seam_suppression =False ,
    use_cmo_bridge =False ,
    cmo_max_offset =2.0 ,
    use_fourier_boundary_stmb =False ,
    fourier_boundary_freq_size =16 ,
    use_evidence_routing =False ,
    use_event_trigger =False ,
    trigger_threshold =0.15 ,
    trigger_hard_inference =True ,
    trigger_block_size =1 ,
    evidence_routing_levels =None ,
    use_progressive_reliability_aer =False ,
    pr_aer_levels =None ,
    pr_aer_agreement_channels =8 ,
    pr_aer_agreement_local_kernel =5 ,
    pr_aer_stable_to_detail_cap =0.03 ,
    pr_aer_reliability_bias =0.0 ,
    pr_aer_suppress_reliability_discount =0.5 ,
    use_bag_boundary_prior_aer =False ,
    bag_boundary_prior_levels =None ,
    bag_boundary_hidden_channels =0 ,
    bag_detail_gain =0.35 ,
    bag_stable_to_detail_discount =0.85 ,
    bag_suppress_discount =0.40 ,
    bag_trigger_gain =0.15 ,
    bag_scale_init =-2.0 ,
    force_no_suppress =False ,
    use_residual_calibration =False ,
    residual_calibration_insert =None ,
    residual_calibration_iters =4 ,
    residual_calibration_identity_bias =1.5 ,
    residual_calibration_eps =1e-6 ,
    use_mgu_aer =False ,
    mgu_levels =None ,
    mgu_ratio =8 ,
    mgu_min_channels =8 ,
    mgu_kernel_size =5 ,
    mgu_residual_init =-3.0 ,
    mgu_scale_cap =0.25 ,
    mgu_gate_init =0.0 ,
    mgu_norm ="group",
    mgu_rms_guard =True ,
    mgu_rms_min =0.5 ,
    mgu_rms_max =1.5 ,
    use_prior_fit_conv =False ,
    prior_levels =None ,
    detail_prior_weight =0.75 ,
    stable_prior_weight =0.35 ,
    prior_cell_size =7 ,
    prior_hidden_channels =8 ,
    prior_offset_gate =False ,
    use_topo_evidence =False ,
    topo_evidence_levels =None ,
    topo_evidence_weight =0.35 ,
    topo_trigger_weight =0.20 ,
    topo_suppress_weight =0.20 ,
    use_topo_fit_conv =False ,
    topo_fit_levels =None ,
    topo_fit_weight =0.35 ,
    use_crack_layer_refine =False ,
    crack_layer_refine_levels =None ,
    crack_layer_refine_mid_ratio =0.5 ,
    crack_layer_refine_scale_init =-3.0 ,
    crack_layer_refine_gate_bias =-1.0 ,
    crack_layer_refine_detail_weight =1.0 ,
    crack_layer_refine_stable_weight =1.0 ,
    crack_layer_refine_mode ="legacy",
    crack_layer_refine_gap_weight =0.6 ,
    crack_layer_refine_semantic_detach =True ,
    crack_layer_refine_straight_suppress_weight =0.35 ,
    crack_layer_refine_max_scale =None ,
    crack_layer_refine_l2_stable_weight =None ,
    use_token_mixer =False ,
    token_mixer_insert ="bottleneck_only",
    token_mixer_grid =8 ,
    token_mixer_heads =4 ,
    token_mixer_mlp_ratio =1.5 ,
    token_mixer_residual_init =-3.0 ,
    use_refine_head =False ,
    refine_mid_dim =8 ,
    refine_residual_main_head =True ,
    refine_scale_init =-3.0 ,
    use_adaptive_bottleneck =False ,
    adaptive_bottleneck_reduction =16 ,
    adaptive_bottleneck_use_channel_gate =True ,
    adaptive_bottleneck_use_spatial_gate =True ,
    adaptive_bottleneck_use_directional =True ,
    use_contour_prior_bottleneck =False ,
    contour_prior_hidden_channels =None ,
    contour_prior_scale_init =-3.0 ,
    use_stitch_bottleneck_guided_fusion =False ,
    stitch_bottleneck_guided_fusion_reduction =16 ,
    fit_conv_learn_offsets =True ,
    fit_conv_direction_mixing =None ,
    sra_direction_mode ="adaptive",
    ):
        super ().__init__ ()
        c1 ,c2 ,c3 ,c4 =channels 
        self .pool =nn .MaxPool2d (2 ,2 )
        self .use_bridges =use_bridges 
        self .fusion_mode =str (fusion_mode or "late")
        if self .fusion_mode in {"ot","stable_ot"}:
            raise ValueError ("OT alignment retired; use late or conflict_guided fusion.")
        if self .fusion_mode not in {"late","conflict_guided"}:
            raise ValueError ("Unsupported fusion_mode '%s'; use late or conflict_guided."%self .fusion_mode )
        self .use_fit_conv =use_fit_conv 
        self .use_dynamic_sample =use_dynamic_sample 
        self .use_directional_fit_conv =use_directional_fit_conv 
        self .use_consistency_guided_fit_conv =bool (use_consistency_guided_fit_conv and use_fit_conv )
        self .use_gate_descriptor =use_gate_descriptor 
        self .use_reparam =use_reparam 
        self .detail_conv_type =detail_conv_type or "auto"
        self .stable_conv_type =stable_conv_type or "auto"
        self .use_seam_suppression =use_seam_suppression 
        self .use_cmo_bridge =use_cmo_bridge 
        self .use_fourier_boundary_stmb =use_fourier_boundary_stmb 
        self .use_evidence_routing =use_evidence_routing 
        self .force_no_suppress =bool (force_no_suppress )
        self .sra_direction_mode =str (sra_direction_mode )
        self .fit_conv_learn_offsets =bool (fit_conv_learn_offsets )
        self .fit_conv_direction_mixing =fit_conv_direction_mixing 
        self .evidence_routing_levels =set (evidence_routing_levels or [4 ,3 ,2 ,1 ])
        if isinstance (cg_fit_levels ,int ):
            cg_fit_levels =[cg_fit_levels ]
        self .cg_fit_levels =set (cg_fit_levels or [1 ,2 ,3 ,4 ])
        self .use_progressive_reliability_aer =bool (use_progressive_reliability_aer and use_evidence_routing )
        if isinstance (pr_aer_levels ,int ):
            pr_aer_levels =[pr_aer_levels ]
        self .pr_aer_levels =set (pr_aer_levels or [4 ,3 ,2 ])
        self .use_bag_boundary_prior_aer =bool (use_bag_boundary_prior_aer and use_evidence_routing )
        if isinstance (bag_boundary_prior_levels ,int ):
            bag_boundary_prior_levels =[bag_boundary_prior_levels ]
        self .bag_boundary_prior_levels =set (bag_boundary_prior_levels or [3 ,2 ])
        self .use_mgu_aer =bool (use_mgu_aer )
        if isinstance (mgu_levels ,int ):
            mgu_levels =[mgu_levels ]
        self .mgu_levels =set (mgu_levels or [4 ,3 ])
        self .use_residual_calibration =bool (use_residual_calibration )
        if residual_calibration_insert is None :
            residual_calibration_insert =["aer"]if self .use_residual_calibration else []
        if isinstance (residual_calibration_insert ,str ):
            residual_calibration_insert =[residual_calibration_insert ]
        self .residual_calibration_insert =set (str (x ).lower ()for x in residual_calibration_insert )
        use_aer_dsrc =self .use_residual_calibration and ("aer"in self .residual_calibration_insert )
        self .residual_calibration_iters =int (residual_calibration_iters )
        self .residual_calibration_identity_bias =float (residual_calibration_identity_bias )
        self .residual_calibration_eps =float (residual_calibration_eps )
        self .use_prior_fit_conv =bool (use_prior_fit_conv )
        self .prior_levels =set (prior_levels or [2 ,3 ,4 ])
        self .use_topo_evidence =bool (use_topo_evidence )
        if isinstance (topo_evidence_levels ,int ):
            topo_evidence_levels =[topo_evidence_levels ]
        self .topo_evidence_levels =set (topo_evidence_levels or [4 ,3 ,2 ])
        self .use_topo_fit_conv =bool (use_topo_fit_conv )
        if isinstance (topo_fit_levels ,int ):
            topo_fit_levels =[topo_fit_levels ]
        self .topo_fit_levels =set (topo_fit_levels or [3 ,2 ])
        self .use_crack_layer_refine =bool (use_crack_layer_refine )
        if isinstance (crack_layer_refine_levels ,int ):
            crack_layer_refine_levels =[crack_layer_refine_levels ]
        self .crack_layer_refine_levels =set (crack_layer_refine_levels or [3 ,2 ])
        self .crack_layer_refine_mode =str (crack_layer_refine_mode or "legacy").lower ()
        self .use_token_mixer =bool (use_token_mixer )
        self .use_refine_head =bool (use_refine_head )
        self .refine_residual_main_head =bool (refine_residual_main_head )
        self .use_adaptive_bottleneck =bool (use_adaptive_bottleneck )
        self .use_contour_prior_bottleneck =bool (use_contour_prior_bottleneck )
        self .use_stitch_bottleneck_guided_fusion =bool (use_stitch_bottleneck_guided_fusion )
        self .last_fusion_stats =[]
        self .last_layer_refine_stats =[]
        self .last_contour_prior_stats =[]
        self .last_contour_prior_aux =None 
        if prior_offset_gate :
            print ("[Enhanced-AER] prior_offset_gate=True is ignored in the stable-lite implementation.")

        def resolve_level_strengths (values ,defaults ):
            if values is None :
                values =defaults 
            if isinstance (values ,(int ,float )):
                values =[float (values )]*4 
            values =[float (v )for v in values ]
            if not values :
                values =list (defaults )
            while len (values )<4 :
                values .append (values [-1 ])
            return {idx +1 :values [idx ]for idx in range (4 )}

        self .cg_private_strengths =resolve_level_strengths (
        cg_private_strengths ,
        [1.35 ,1.20 ,1.00 ,0.90 ],
        )
        self .cg_shared_strengths =resolve_level_strengths (
        cg_shared_strengths ,
        [0.20 ,0.35 ,0.85 ,0.25 ],
        )

        def encoder_kwargs_for (level ,stable_branch =False ):
            return {
            "use_fit_conv":use_fit_conv ,
            "fit_conv_points":fit_conv_points ,
            "directional_fit_conv":use_directional_fit_conv ,
            "use_seam_suppression":False if stable_branch else use_seam_suppression ,
            "use_prior_fit_conv":self .use_prior_fit_conv and (level in self .prior_levels ),
            "use_topo_fit_conv":self .use_topo_fit_conv and (level in self .topo_fit_levels ),
            "deg_weight":stable_prior_weight if stable_branch else detail_prior_weight ,
            "topo_fit_weight":topo_fit_weight ,
            "prior_cell_size":prior_cell_size ,
            "prior_hidden_channels":prior_hidden_channels ,
            "use_consistency_guided":self .use_consistency_guided_fit_conv and (level in self .cg_fit_levels ),
            "use_reparam":use_reparam ,
            "deploy_reparam":deploy_reparam ,
            "gate_descriptor_freq_size":gate_descriptor_freq_size ,
            }

        self .detail_enc1 =make_encoder_block (3 ,c1 ,self .detail_conv_type ,**encoder_kwargs_for (1 ,False ))
        self .detail_enc2 =make_encoder_block (c1 ,c2 ,self .detail_conv_type ,**encoder_kwargs_for (2 ,False ))
        self .detail_enc3 =make_encoder_block (c2 ,c3 ,self .detail_conv_type ,**encoder_kwargs_for (3 ,False ))
        self .detail_enc4 =make_encoder_block (c3 ,c4 ,self .detail_conv_type ,**encoder_kwargs_for (4 ,False ))

        self .stable_enc1 =make_encoder_block (3 ,c1 ,self .stable_conv_type ,**encoder_kwargs_for (1 ,True ))
        self .stable_enc2 =make_encoder_block (c1 ,c2 ,self .stable_conv_type ,**encoder_kwargs_for (2 ,True ))
        self .stable_enc3 =make_encoder_block (c2 ,c3 ,self .stable_conv_type ,**encoder_kwargs_for (3 ,True ))
        self .stable_enc4 =make_encoder_block (c3 ,c4 ,self .stable_conv_type ,**encoder_kwargs_for (4 ,True ))

        def make_stage_agreement (level ,in_channels ):
            if not (self .use_consistency_guided_fit_conv and level in self .cg_fit_levels ):
                return None 
            return LocalAgreementEstimator (
            in_channels ,
            hidden_channels =cg_agreement_channels ,
            local_kernel =cg_agreement_local_kernel ,
            )

        self .cg_agreement1 =make_stage_agreement (1 ,3 )
        self .cg_agreement2 =make_stage_agreement (2 ,c1 )
        self .cg_agreement3 =make_stage_agreement (3 ,c2 )
        self .cg_agreement4 =make_stage_agreement (4 ,c3 )

        self .cmo_bridge =CrossModalOffsetBridge (c4 ,cmo_max_offset )if use_cmo_bridge else None 

        # Bottleneck: use adaptive bottleneck when enabled, otherwise keep the original pair.
        if self .use_adaptive_bottleneck :
            self .adaptive_bottleneck =AdaptiveModalityBottleneck (
            c4 ,
            bottleneck_channels ,
            reduction =adaptive_bottleneck_reduction ,
            use_channel_gate =adaptive_bottleneck_use_channel_gate ,
            use_spatial_gate =adaptive_bottleneck_use_spatial_gate ,
            use_directional =adaptive_bottleneck_use_directional ,
            use_contour_prior =self .use_contour_prior_bottleneck ,
            contour_prior_hidden_channels =contour_prior_hidden_channels ,
            contour_prior_scale_init =contour_prior_scale_init ,
            use_reparam =use_reparam ,
            deploy_reparam =deploy_reparam ,
            )
        else :
            self .detail_bottleneck =ConvBottleneck (c4 ,bottleneck_channels ,use_reparam ,deploy_reparam )
            self .stable_bottleneck =ConvBottleneck (c4 ,bottleneck_channels ,use_reparam ,deploy_reparam )
            self .contour_prior_gate =(
            CrackContourPriorGate (
            bottleneck_channels ,
            hidden_channels =contour_prior_hidden_channels ,
            scale_init =contour_prior_scale_init ,
            use_reparam =use_reparam ,
            deploy_reparam =deploy_reparam ,
            )
            if self .use_contour_prior_bottleneck 
            else None 
            )
        if self .use_stitch_bottleneck_guided_fusion :
            self .stitch_bottleneck_guided_fusion =StitchBottleneckGuidedFusion (
            bottleneck_channels ,
            guidance_reduction =stitch_bottleneck_guided_fusion_reduction ,
            use_reparam =use_reparam ,
            deploy_reparam =deploy_reparam ,
            )
        else :
            self .stitch_bottleneck_guided_fusion =None 
        if self .use_token_mixer and str (token_mixer_insert or "bottleneck_only")=="bottleneck_only":
            self .detail_transmixer_b =TokenMixerLite (
            bottleneck_channels ,
            token_grid =token_mixer_grid ,
            num_heads =token_mixer_heads ,
            mlp_ratio =token_mixer_mlp_ratio ,
            residual_init =token_mixer_residual_init ,
            use_reparam =use_reparam ,
            deploy_reparam =deploy_reparam ,
            )
            self .stable_transmixer_b =TokenMixerLite (
            bottleneck_channels ,
            token_grid =token_mixer_grid ,
            num_heads =token_mixer_heads ,
            mlp_ratio =token_mixer_mlp_ratio ,
            residual_init =token_mixer_residual_init ,
            use_reparam =use_reparam ,
            deploy_reparam =deploy_reparam ,
            )
        else :
            if self .use_token_mixer :
                print ("[Enhanced-AER] token_mixer_insert supports only 'bottleneck_only'; fallback to identity.")
            self .detail_transmixer_b =nn .Identity ()
            self .stable_transmixer_b =nn .Identity ()

        def up_block (in_channels ,skip_channels ,out_channels ):
            if use_dynamic_sample :
                return DynamicSampleUpBlock (
                in_channels ,
                skip_channels ,
                out_channels ,
                dysample_groups ,
                use_reparam ,
                deploy_reparam ,
                )
            return BilinearUpBlock (in_channels ,skip_channels ,out_channels ,use_reparam ,deploy_reparam )

        self .detail_dec4 =up_block (bottleneck_channels ,c4 ,c4 )
        self .detail_dec3 =up_block (c4 ,c3 ,c3 )
        self .detail_dec2 =up_block (c3 ,c2 ,c2 )
        self .detail_dec1 =up_block (c2 ,c1 ,c1 )

        self .stable_dec4 =up_block (bottleneck_channels ,c4 ,c4 )
        self .stable_dec3 =up_block (c4 ,c3 ,c3 )
        self .stable_dec2 =up_block (c3 ,c2 ,c2 )
        self .stable_dec1 =up_block (c2 ,c1 ,c1 )

        if use_bridges and use_evidence_routing :
            routing_kwargs ={
            "use_reparam":use_reparam ,
            "deploy_reparam":deploy_reparam ,
            "use_event_trigger":use_event_trigger ,
            "trigger_threshold":trigger_threshold ,
            "trigger_hard_inference":trigger_hard_inference ,
            "trigger_block_size":trigger_block_size ,
            "use_residual_calibration":use_aer_dsrc ,
            "residual_calibration_iters":residual_calibration_iters ,
            "residual_calibration_identity_bias":residual_calibration_identity_bias ,
            "residual_calibration_eps":residual_calibration_eps ,
            "mgu_ratio":mgu_ratio ,
            "mgu_min_channels":mgu_min_channels ,
            "mgu_kernel_size":mgu_kernel_size ,
            "mgu_residual_init":mgu_residual_init ,
            "mgu_scale_cap":mgu_scale_cap ,
            "mgu_gate_init":mgu_gate_init ,
            "mgu_norm":mgu_norm ,
            "mgu_rms_guard":mgu_rms_guard ,
            "mgu_rms_min":mgu_rms_min ,
            "mgu_rms_max":mgu_rms_max ,
            "topo_evidence_weight":topo_evidence_weight ,
            "topo_trigger_weight":topo_trigger_weight ,
            "topo_suppress_weight":topo_suppress_weight ,
            "reliability_cue_channels":pr_aer_agreement_channels ,
            "reliability_local_kernel":pr_aer_agreement_local_kernel ,
            "stable_to_detail_cap":pr_aer_stable_to_detail_cap ,
            "reliability_bias":pr_aer_reliability_bias ,
            "suppress_reliability_discount":pr_aer_suppress_reliability_discount ,
            "bag_boundary_hidden_channels":bag_boundary_hidden_channels ,
            "bag_detail_gain":bag_detail_gain ,
            "bag_stable_to_detail_discount":bag_stable_to_detail_discount ,
            "bag_suppress_discount":bag_suppress_discount ,
            "bag_trigger_gain":bag_trigger_gain ,
            "bag_scale_init":bag_scale_init ,
            "force_no_suppress":self .force_no_suppress ,
            "sra_direction_mode":self .sra_direction_mode ,
            }

            def make_evidence_route (level ,level_channels ):
                if level not in self .evidence_routing_levels :
                    return None 
                route_kwargs =dict (routing_kwargs )
                route_kwargs ["level"]=level 
                route_kwargs ["use_mgu_update"]=self .use_mgu_aer and (level in self .mgu_levels )
                route_kwargs ["use_topo_evidence"]=self .use_topo_evidence and (level in self .topo_evidence_levels )
                route_kwargs ["use_progressive_reliability"]=(
                self .use_progressive_reliability_aer and (level in self .pr_aer_levels )
                )
                route_kwargs ["use_bag_boundary_prior"]=(
                self .use_bag_boundary_prior_aer and (level in self .bag_boundary_prior_levels )
                )
                return AERBlock (level_channels ,**route_kwargs )

            self .evidence_route4 =(
            make_evidence_route (4 ,c4 )
            )
            self .evidence_route3 =(
            make_evidence_route (3 ,c3 )
            )
            self .evidence_route2 =(
            make_evidence_route (2 ,c2 )
            )
            self .evidence_route1 =(
            make_evidence_route (1 ,c1 )
            )
            self .detail4_to_stable1 =IdentityBridge ()
            self .detail3_to_stable2 =IdentityBridge ()
            self .stable2_to_detail3 =IdentityBridge ()
            self .stable1_to_detail4 =IdentityBridge ()
        elif use_bridges :
            bridge_kwargs ={
            "use_gate_descriptor":use_gate_descriptor ,
            "gate_descriptor_channels":gate_descriptor_channels ,
            "gate_descriptor_freq_size":gate_descriptor_freq_size ,
            "use_reparam":use_reparam ,
            "deploy_reparam":deploy_reparam ,
            }
            refiner_kwargs ={
            "use_fit_conv":use_fit_conv ,
            "fit_conv_points":fit_conv_points ,
            "directional_fit_conv":use_directional_fit_conv ,
            "use_gate_descriptor":use_gate_descriptor ,
            "gate_descriptor_channels":gate_descriptor_channels ,
            "gate_descriptor_freq_size":gate_descriptor_freq_size ,
            "use_reparam":use_reparam ,
            "deploy_reparam":deploy_reparam ,
            }
            if use_fourier_boundary_stmb :
                self .detail4_to_stable1 =FourierBoundaryCrossAttentionSTMB (
                c4 ,
                c4 ,
                freq_size =fourier_boundary_freq_size ,
                use_reparam =use_reparam ,
                deploy_reparam =deploy_reparam ,
                )
                self .detail3_to_stable2 =FourierBoundaryCrossAttentionSTMB (
                c3 ,
                c3 ,
                freq_size =fourier_boundary_freq_size ,
                use_reparam =use_reparam ,
                deploy_reparam =deploy_reparam ,
                )
            else :
                self .detail4_to_stable1 =STMBDetailToStable (c4 ,c4 ,bridge_mode ,**bridge_kwargs )
                self .detail3_to_stable2 =STMBDetailToStable (c3 ,c3 ,bridge_mode ,**bridge_kwargs )
            self .stable2_to_detail3 =TVRBStableToDetail (c2 ,c2 ,refiner_mode ,**refiner_kwargs )
            self .stable1_to_detail4 =TVRBStableToDetail (c1 ,c1 ,refiner_mode ,**refiner_kwargs )
        else :
            self .detail4_to_stable1 =IdentityBridge ()
            self .detail3_to_stable2 =IdentityBridge ()
            self .stable2_to_detail3 =IdentityBridge ()
            self .stable1_to_detail4 =IdentityBridge ()

        refine_kwargs ={
        "mid_ratio":crack_layer_refine_mid_ratio ,
        "scale_init":crack_layer_refine_scale_init ,
        "gate_bias":crack_layer_refine_gate_bias ,
        "detail_gate_weight":crack_layer_refine_detail_weight ,
        "stable_gate_weight":crack_layer_refine_stable_weight ,
        "mode":self .crack_layer_refine_mode ,
        "gap_weight":crack_layer_refine_gap_weight ,
        "semantic_detach":crack_layer_refine_semantic_detach ,
        "straight_suppress_weight":crack_layer_refine_straight_suppress_weight ,
        "max_scale":crack_layer_refine_max_scale ,
        "use_reparam":use_reparam ,
        "deploy_reparam":deploy_reparam ,
        }
        self .layer_refine3 =(
        CrackLayerRefineBlock (c4 ,c3 ,**refine_kwargs )
        if self .use_crack_layer_refine and 3 in self .crack_layer_refine_levels 
        else None 
        )
        refine2_kwargs =dict (refine_kwargs )
        if crack_layer_refine_l2_stable_weight is not None :
            refine2_kwargs ["stable_gate_weight"]=crack_layer_refine_l2_stable_weight 
        self .layer_refine2 =(
        CrackLayerRefineBlock (c3 ,c2 ,**refine2_kwargs )
        if self .use_crack_layer_refine and 2 in self .crack_layer_refine_levels 
        else None 
        )

        self .dropout =nn .Dropout2d (dropout )if dropout >0 else nn .Identity ()
        self .detail_mask_head =nn .Conv2d (c1 ,1 ,1 )
        self .stable_mask_head =nn .Conv2d (c1 ,1 ,1 )

        if self .fusion_mode =="conflict_guided":
            self .fusion_head =ConflictGuidedFusionHead (
            c1 ,
            1 ,
            cue_channels =max (1 ,int (conflict_cue_channels )),
            cue_weight =conflict_cue_weight ,
            local_kernel =conflict_local_kernel ,
            use_reparam =use_reparam ,
            deploy_reparam =deploy_reparam ,
            )
        else :
            self .fusion_head =FeatureFusionHead (
            c1 ,
            1 ,
            use_reparam =use_reparam ,
            deploy_reparam =deploy_reparam ,
            )

        if self .use_refine_head :
            srf_cue_channels =max (1 ,int (conflict_cue_channels ))if self .fusion_mode =="conflict_guided"else 0 
            self .srf_head =DualModalRefineHead (
            [c1 ,c2 ,c3 ,c4 ],
            mid_dim =refine_mid_dim ,
            cue_channels =srf_cue_channels ,
            out_channels =1 ,
            use_reparam =use_reparam ,
            deploy_reparam =deploy_reparam ,
            )
            self .srf_scale =nn .Parameter (torch .tensor (float (refine_scale_init )))
        else :
            self .srf_head =None 
            self .srf_scale =None 

        self .presence_head =PresenceHead (c1 *2 ,max (c1 ,16 ))
        self .model_name ="AERModel"
        extras =[]
        if use_fit_conv :
            extras .append ("FiTConv")
        if self .use_consistency_guided_fit_conv :
            extras .append ("CGFiTConv")
        if use_directional_fit_conv :
            extras .append ("Directional")
        if use_dynamic_sample :
            extras .append ("DynamicSample")
        if use_gate_descriptor :
            extras .append ("SFGate")
        if use_fourier_boundary_stmb :
            extras .append ("FBCA-STMB")
        if use_evidence_routing :
            extras .append ("AER")
        if self .use_progressive_reliability_aer :
            extras .append ("PRAER")
        if self .use_bag_boundary_prior_aer :
            extras .append ("BagAER")
        if self .use_mgu_aer :
            extras .append ("EP-MGU-AER")
        if use_event_trigger :
            extras .append ("BE")
        if self .use_residual_calibration and ("aer"in self .residual_calibration_insert ):
            extras .append ("ResidualCalib")
        if self .use_prior_fit_conv :
            extras .append ("PriorDir")
        if self .use_topo_evidence :
            extras .append ("TopoAER")
        if self .use_topo_fit_conv :
            extras .append ("TopoFiT")
        if self .use_crack_layer_refine :
            extras .append ("CGLRv2"if self .crack_layer_refine_mode =="semantic_gap"else "CGLR")
        if self .use_token_mixer :
            extras .append ("TokenMix")
        if self .use_refine_head :
            extras .append ("RefineHead")
        if self .use_adaptive_bottleneck :
            extras .append ("AdaptiveBottleneck")
        if self .use_stitch_bottleneck_guided_fusion :
            extras .append ("StitchBottleneckGF")
        if self .use_contour_prior_bottleneck :
            extras .append ("ContourPrior")
        if self .fusion_mode =="conflict_guided":
            extras .append ("ConflictFusion")
        if use_reparam :
            extras .append ("Reparam")
        if self .detail_conv_type not in [None ,"auto"]:
            extras .append ("D=%s"%self .detail_conv_type )
        if self .stable_conv_type not in [None ,"auto"]:
            extras .append ("S=%s"%self .stable_conv_type )
        if use_seam_suppression :
            extras .append ("Seam")
        if use_cmo_bridge :
            extras .append ("CMO")
        suffix ="+".join (extras )if extras else "Plain"
        self .variant ="%s_%s_%s"%(bridge_mode ,refiner_mode ,suffix )

        # Apply controlled sampling switches to every DLSC instance, including
        # the RGB/IR-specific blocks whose constructors enable direction gates.
        for module in self .modules ():
            if isinstance (module ,FiTConv2d ):
                module .learn_offsets =self .fit_conv_learn_offsets 
                module .offset .requires_grad_ (module .learn_offsets )
                if fit_conv_direction_mixing is not None :
                    module .direction_adaptive =bool (fit_conv_direction_mixing )
                    if module .direction_adaptive and module .orientation_gate is None :
                        raise ValueError ("Direction mixing requires a DLSC orientation gate")
                    if module .orientation_gate is not None :
                        module .orientation_gate .requires_grad_ (module .direction_adaptive )

    def stage_agreement (self ,level ,detail_feat ,stable_feat ):
        module =getattr (self ,"cg_agreement%d"%int (level ),None )
        if module is None :
            return None 
        return module (detail_feat ,stable_feat )

    def encode_pair (self ,detail ,stable ):
        agreement1 =self .stage_agreement (1 ,detail ,stable )
        d1 =self .detail_enc1 (
        detail ,
        agreement_map =agreement1 ,
        shared_strength =self .cg_shared_strengths [1 ],
        private_strength =self .cg_private_strengths [1 ],
        )
        s1 =self .stable_enc1 (
        stable ,
        agreement_map =agreement1 ,
        shared_strength =self .cg_shared_strengths [1 ],
        private_strength =self .cg_private_strengths [1 ],
        )

        d1_in =self .pool (d1 )
        s1_in =self .pool (s1 )
        agreement2 =self .stage_agreement (2 ,d1_in ,s1_in )
        d2 =self .detail_enc2 (
        d1_in ,
        agreement_map =agreement2 ,
        shared_strength =self .cg_shared_strengths [2 ],
        private_strength =self .cg_private_strengths [2 ],
        )
        s2 =self .stable_enc2 (
        s1_in ,
        agreement_map =agreement2 ,
        shared_strength =self .cg_shared_strengths [2 ],
        private_strength =self .cg_private_strengths [2 ],
        )

        d2_in =self .pool (d2 )
        s2_in =self .pool (s2 )
        agreement3 =self .stage_agreement (3 ,d2_in ,s2_in )
        d3 =self .detail_enc3 (
        d2_in ,
        agreement_map =agreement3 ,
        shared_strength =self .cg_shared_strengths [3 ],
        private_strength =self .cg_private_strengths [3 ],
        )
        s3 =self .stable_enc3 (
        s2_in ,
        agreement_map =agreement3 ,
        shared_strength =self .cg_shared_strengths [3 ],
        private_strength =self .cg_private_strengths [3 ],
        )

        d3_in =self .pool (d3 )
        s3_in =self .pool (s3 )
        agreement4 =self .stage_agreement (4 ,d3_in ,s3_in )
        d4 =self .detail_enc4 (
        d3_in ,
        agreement_map =agreement4 ,
        shared_strength =self .cg_shared_strengths [4 ],
        private_strength =self .cg_private_strengths [4 ],
        )
        s4 =self .stable_enc4 (
        s3_in ,
        agreement_map =agreement4 ,
        shared_strength =self .cg_shared_strengths [4 ],
        private_strength =self .cg_private_strengths [4 ],
        )
        return d1 ,d2 ,d3 ,d4 ,s1 ,s2 ,s3 ,s4 

    def encode_detail (self ,x ):
        e1 =self .detail_enc1 (x )
        e2 =self .detail_enc2 (self .pool (e1 ))
        e3 =self .detail_enc3 (self .pool (e2 ))
        e4 =self .detail_enc4 (self .pool (e3 ))
        return e1 ,e2 ,e3 ,e4 

    def encode_stable (self ,x ):
        e1 =self .stable_enc1 (x )
        e2 =self .stable_enc2 (self .pool (e1 ))
        e3 =self .stable_enc3 (self .pool (e2 ))
        e4 =self .stable_enc4 (self .pool (e3 ))
        return e1 ,e2 ,e3 ,e4 

    def apply_evidence_routing (self ,module ,level ,detail_feat ,stable_feat ):
        if module is None :
            return detail_feat ,stable_feat 
        detail_feat ,stable_feat ,stats =module (detail_feat ,stable_feat ,return_maps =True )
        stats ["level"]=level 
        self .last_fusion_stats .append (stats )
        return detail_feat ,stable_feat 

    def apply_layer_refine (self ,module ,level ,high_detail ,high_stable ,low_detail ,low_stable ):
        if module is None :
            return low_detail ,low_stable 
        low_detail ,low_stable ,stats =module (
        high_detail ,
        high_stable ,
        low_detail ,
        low_stable ,
        return_maps =True ,
        )
        stats ["level"]=level 
        self .last_layer_refine_stats .append (stats )
        return low_detail ,low_stable 

    def record_contour_prior (self ,aux ):
        if not aux :
            return 
        self .last_contour_prior_aux =aux 
        stats =aux .get ("stats")
        if stats :
            self .last_contour_prior_stats .append (stats )

    def forward_features (self ,x ,return_levels =False ):
        self .last_fusion_stats =[]
        self .last_layer_refine_stats =[]
        self .last_contour_prior_stats =[]
        self .last_contour_prior_aux =None 
        detail =x [:,:3 ]
        stable =x [:,3 :6 ]

        if self .use_consistency_guided_fit_conv :
            d1 ,d2 ,d3 ,d4 ,s1 ,s2 ,s3 ,s4 =self .encode_pair (detail ,stable )
        else :
            d1 ,d2 ,d3 ,d4 =self .encode_detail (detail )
            s1 ,s2 ,s3 ,s4 =self .encode_stable (stable )
        if self .cmo_bridge is not None :
            d4 ,s4 =self .cmo_bridge (d4 ,s4 )

            # Bottleneck processing mirrors the constructor choice.
        if self .use_adaptive_bottleneck :
            detail_b ,stable_b =self .adaptive_bottleneck (
            self .pool (d4 ),
            self .pool (s4 ),
            detail_source =detail ,
            stable_source =stable ,
            )
            self .record_contour_prior (getattr (self .adaptive_bottleneck ,"last_contour_prior",None ))
        else :
            detail_b =self .detail_bottleneck (self .pool (d4 ))
            stable_b =self .stable_bottleneck (self .pool (s4 ))
            if self .contour_prior_gate is not None :
                detail_b ,stable_b ,contour_aux =self .contour_prior_gate (
                detail_b ,
                stable_b ,
                detail_source =detail ,
                stable_source =stable ,
                )
                self .record_contour_prior (contour_aux )

        if self .stitch_bottleneck_guided_fusion is not None :
            detail_b ,stable_b =self .stitch_bottleneck_guided_fusion (detail_b ,stable_b )

        detail_b =self .detail_transmixer_b (detail_b )
        stable_b =self .stable_transmixer_b (stable_b )

        if self .use_evidence_routing :
            detail_y1 =self .detail_dec4 (detail_b ,d4 )
            stable_y1 =self .stable_dec4 (stable_b ,s4 )
            detail_y1 ,stable_y1 =self .apply_evidence_routing (self .evidence_route4 ,4 ,detail_y1 ,stable_y1 )

            detail_y2 =self .detail_dec3 (detail_y1 ,d3 )
            stable_y2 =self .stable_dec3 (stable_y1 ,s3 )
            detail_y2 ,stable_y2 =self .apply_layer_refine (
            self .layer_refine3 ,
            3 ,
            detail_y1 ,
            stable_y1 ,
            detail_y2 ,
            stable_y2 ,
            )
            detail_y2 ,stable_y2 =self .apply_evidence_routing (self .evidence_route3 ,3 ,detail_y2 ,stable_y2 )

            detail_y3 =self .detail_dec2 (detail_y2 ,d2 )
            stable_y3 =self .stable_dec2 (stable_y2 ,s2 )
            detail_y3 ,stable_y3 =self .apply_layer_refine (
            self .layer_refine2 ,
            2 ,
            detail_y2 ,
            stable_y2 ,
            detail_y3 ,
            stable_y3 ,
            )
            detail_y3 ,stable_y3 =self .apply_evidence_routing (self .evidence_route2 ,2 ,detail_y3 ,stable_y3 )

            detail_y4 =self .detail_dec1 (detail_y3 ,d1 )
            stable_y4 =self .stable_dec1 (stable_y3 ,s1 )
            detail_y4 ,stable_y4 =self .apply_evidence_routing (self .evidence_route1 ,1 ,detail_y4 ,stable_y4 )
            detail_final =self .dropout (detail_y4 )
            stable_final =self .dropout (stable_y4 )
            if not return_levels :
                return detail_final ,stable_final 
            return {
            "detail_final":detail_final ,
            "stable_final":stable_final ,
            "detail_levels":[detail_final ,detail_y3 ,detail_y2 ,detail_y1 ],
            "stable_levels":[stable_final ,stable_y3 ,stable_y2 ,stable_y1 ],
            }

            # stable 分支先解码，再接收 detail 分支的语义补充。
        stable_y1 =self .stable_dec4 (stable_b ,s4 )
        stable_y1 =self .detail4_to_stable1 (d4 ,stable_y1 )
        stable_y2 =self .stable_dec3 (stable_y1 ,s3 )
        stable_y2 =self .detail3_to_stable2 (d3 ,stable_y2 )
        stable_y3 =self .stable_dec2 (stable_y2 ,s2 )
        stable_y4 =self .stable_dec1 (stable_y3 ,s1 )

        # detail 分支接收 stable 分支的边界/稳定性补偿。
        detail_y1 =self .detail_dec4 (detail_b ,d4 )
        detail_y2 =self .detail_dec3 (detail_y1 ,d3 )
        detail_y3 =self .detail_dec2 (detail_y2 ,d2 )
        detail_y3 =self .stable2_to_detail3 (s2 ,detail_y3 )
        detail_y4 =self .detail_dec1 (detail_y3 ,d1 )
        detail_y4 =self .stable1_to_detail4 (s1 ,detail_y4 )
        detail_final =self .dropout (detail_y4 )
        stable_final =self .dropout (stable_y4 )
        if not return_levels :
            return detail_final ,stable_final 
        return {
        "detail_final":detail_final ,
        "stable_final":stable_final ,
        "detail_levels":[detail_final ,detail_y3 ,detail_y2 ,detail_y1 ],
        "stable_levels":[stable_final ,stable_y3 ,stable_y2 ,stable_y1 ],
        }

    def forward (self ,x ,return_aux =False ):
        if self .use_refine_head :
            features =self .forward_features (x ,return_levels =True )
            detail_feat =features ["detail_final"]
            stable_feat =features ["stable_final"]
            detail_logits =self .detail_mask_head (detail_feat )
            stable_logits =self .stable_mask_head (stable_feat )
            if self .fusion_mode =="conflict_guided":
                old_logits ,cues =self .fusion_head .forward_with_cues (
                detail_feat ,
                stable_feat ,
                detail_logits ,
                stable_logits ,
                )
            else :
                old_logits =self .fusion_head (detail_feat ,stable_feat )
                cues =None 
            refine_logits =self .srf_head (features ["detail_levels"],features ["stable_levels"],cues )
            if self .refine_residual_main_head :
                logits =old_logits +torch .sigmoid (self .srf_scale )*refine_logits 
            else :
                logits =refine_logits 
        else :
            detail_feat ,stable_feat =self .forward_features (x )
            detail_logits =self .detail_mask_head (detail_feat )
            stable_logits =self .stable_mask_head (stable_feat )
            if self .fusion_mode =="conflict_guided":
                logits =self .fusion_head (detail_feat ,stable_feat ,detail_logits ,stable_logits )
            else :
                logits =self .fusion_head (detail_feat ,stable_feat )
            refine_logits =None 

        if not return_aux :
            return logits 

        fused_feat =torch .cat ([detail_feat ,stable_feat ],dim =1 )
        out ={
        "logits":logits ,
        "detail_logits":detail_logits ,
        "stable_logits":stable_logits ,
        "cls_logits":self .presence_head (fused_feat ),
        "fusion_stats":self .last_fusion_stats ,
        "layer_refine_stats":self .last_layer_refine_stats ,
        "contour_prior_stats":self .last_contour_prior_stats ,
        "variant":self .variant ,
        }
        if self .last_contour_prior_aux is not None :
            out ["contour_boundary_logits"]=self .last_contour_prior_aux .get ("boundary_logits")
            out ["contour_sdf"]=self .last_contour_prior_aux .get ("sdf")
        if self .use_refine_head :
            out ["refine_logits"]=refine_logits 
        return out 

    def switch_to_deploy (self ):
        for module in self .modules ():
            if isinstance (module ,ACRepConvBNAct ):
                module .switch_to_deploy ()
        return self 


def make_budgeted_event_aer ():
    return AERModel (
    bridge_mode ="plain",
    refiner_mode ="plain",
    fusion_mode ="conflict_guided",
    conflict_cue_channels =8 ,
    conflict_cue_weight =1.0 ,
    conflict_local_kernel =5 ,
    use_fit_conv =True ,
    use_dynamic_sample =False ,
    use_directional_fit_conv =True ,
    detail_conv_type ="rgb_detail_fit_conv",
    stable_conv_type ="ir_thermal_fit_conv",
    use_evidence_routing =True ,
    use_event_trigger =True ,
    evidence_routing_levels =[4 ,3 ,2 ],
    trigger_threshold =0.20 ,
    trigger_hard_inference =True ,
    trigger_block_size =1 ,
    use_reparam =True ,
    deploy_reparam =False ,
    )


def make_budgeted_event_aer_calibrated ():
    return AERModel (
    bridge_mode ="plain",
    refiner_mode ="plain",
    fusion_mode ="conflict_guided",
    conflict_cue_channels =8 ,
    conflict_cue_weight =1.0 ,
    conflict_local_kernel =5 ,
    use_fit_conv =True ,
    use_dynamic_sample =False ,
    use_directional_fit_conv =True ,
    detail_conv_type ="rgb_detail_fit_conv",
    stable_conv_type ="ir_thermal_fit_conv",
    use_evidence_routing =True ,
    use_event_trigger =True ,
    evidence_routing_levels =[4 ,3 ,2 ],
    trigger_threshold =0.20 ,
    trigger_hard_inference =True ,
    trigger_block_size =1 ,
    use_residual_calibration =True ,
    residual_calibration_insert =["aer"],
    residual_calibration_iters =4 ,
    residual_calibration_identity_bias =1.5 ,
    residual_calibration_eps =1e-6 ,
    use_reparam =True ,
    deploy_reparam =False ,
    )


def make_budgeted_event_aer_ep_mgu ():
    return AERModel (
    bridge_mode ="plain",
    refiner_mode ="plain",
    fusion_mode ="conflict_guided",
    conflict_cue_channels =8 ,
    conflict_cue_weight =1.0 ,
    conflict_local_kernel =5 ,
    use_fit_conv =True ,
    use_dynamic_sample =False ,
    use_directional_fit_conv =True ,
    detail_conv_type ="rgb_detail_fit_conv",
    stable_conv_type ="ir_thermal_fit_conv",
    use_evidence_routing =True ,
    use_event_trigger =True ,
    evidence_routing_levels =[4 ,3 ,2 ],
    trigger_threshold =0.20 ,
    trigger_hard_inference =True ,
    trigger_block_size =1 ,
    use_mgu_aer =True ,
    mgu_levels =[4 ,3 ],
    mgu_ratio =8 ,
    mgu_min_channels =8 ,
    mgu_kernel_size =5 ,
    mgu_residual_init =-3.0 ,
    mgu_scale_cap =0.25 ,
    mgu_gate_init =0.0 ,
    mgu_norm ="group",
    mgu_rms_guard =True ,
    mgu_rms_min =0.5 ,
    mgu_rms_max =1.5 ,
    use_reparam =True ,
    deploy_reparam =False ,
    )


def make_budgeted_event_aer_calibrated_ep_mgu ():
    return AERModel (
    bridge_mode ="plain",
    refiner_mode ="plain",
    fusion_mode ="conflict_guided",
    conflict_cue_channels =8 ,
    conflict_cue_weight =1.0 ,
    conflict_local_kernel =5 ,
    use_fit_conv =True ,
    use_dynamic_sample =False ,
    use_directional_fit_conv =True ,
    detail_conv_type ="rgb_detail_fit_conv",
    stable_conv_type ="ir_thermal_fit_conv",
    use_evidence_routing =True ,
    use_event_trigger =True ,
    evidence_routing_levels =[4 ,3 ,2 ],
    trigger_threshold =0.20 ,
    trigger_hard_inference =True ,
    trigger_block_size =1 ,
    use_residual_calibration =True ,
    residual_calibration_insert =["aer"],
    residual_calibration_iters =4 ,
    residual_calibration_identity_bias =1.5 ,
    residual_calibration_eps =1e-6 ,
    use_mgu_aer =True ,
    mgu_levels =[4 ,3 ],
    mgu_ratio =8 ,
    mgu_min_channels =8 ,
    mgu_kernel_size =5 ,
    mgu_residual_init =-3.0 ,
    mgu_scale_cap =0.25 ,
    mgu_gate_init =0.0 ,
    mgu_norm ="group",
    mgu_rms_guard =True ,
    mgu_rms_min =0.5 ,
    mgu_rms_max =1.5 ,
    use_reparam =True ,
    deploy_reparam =False ,
    )


def make_dual_branch_net ():
    return AERModel (
    bridge_mode ="plain",
    refiner_mode ="plain",
    use_fit_conv =True ,
    use_dynamic_sample =True ,
    )


def make_reliability_net ():
    return AERModel (
    bridge_mode ="reliability",
    refiner_mode ="reliability",
    use_fit_conv =True ,
    use_dynamic_sample =True ,
    use_directional_fit_conv =True ,
    use_gate_descriptor =True ,
    )


def make_dual_unet_baseline ():
    return AERModel (use_bridges =False ,bridge_mode ="plain",refiner_mode ="plain")


def make_edge_bridge_net ():
    return AERModel (
    bridge_mode ="edge",
    refiner_mode ="stability",
    use_fit_conv =True ,
    use_dynamic_sample =True ,
    )


def make_uncertainty_bridge_net ():
    return AERModel (
    bridge_mode ="uncertainty",
    refiner_mode ="uncertainty",
    use_fit_conv =True ,
    use_dynamic_sample =True ,
    )


def make_barrier_bridge_net ():
    return AERModel (
    bridge_mode ="barrier",
    refiner_mode ="barrier",
    use_fit_conv =True ,
    use_dynamic_sample =True ,
    )


def make_retired_ot_fusion ():
    raise ValueError ("OT alignment retired; use late or conflict_guided fusion.")


def make_event_bridge_net ():
    return AERModel (
    bridge_mode ="event",
    refiner_mode ="event",
    use_fit_conv =True ,
    use_dynamic_sample =True ,
    )


def make_directional_fit_conv_net ():
    return AERModel (
    bridge_mode ="plain",
    refiner_mode ="plain",
    use_fit_conv =True ,
    use_dynamic_sample =True ,
    use_directional_fit_conv =True ,
    )


def make_descriptor_gate_net ():
    return AERModel (
    bridge_mode ="reliability",
    refiner_mode ="reliability",
    use_fit_conv =True ,
    use_dynamic_sample =True ,
    use_directional_fit_conv =True ,
    use_gate_descriptor =True ,
    )


def make_reparam_net ():
    return AERModel (
    bridge_mode ="reliability",
    refiner_mode ="reliability",
    use_fit_conv =True ,
    use_dynamic_sample =True ,
    use_directional_fit_conv =True ,
    use_gate_descriptor =True ,
    use_reparam =True ,
    )


def make_full_reliability_net ():
    return make_reparam_net ()


def make_rgb_detail_fit_conv ():
    return AERModel (
    bridge_mode ="reliability",
    refiner_mode ="reliability",
    use_fit_conv =True ,
    use_dynamic_sample =True ,
    use_directional_fit_conv =True ,
    use_gate_descriptor =True ,
    detail_conv_type ="rgb_detail_fit_conv",
    stable_conv_type ="directional_fit_conv",
    )


def make_ir_thermal_fit_conv ():
    return AERModel (
    bridge_mode ="reliability",
    refiner_mode ="reliability",
    use_fit_conv =True ,
    use_dynamic_sample =True ,
    use_directional_fit_conv =True ,
    use_gate_descriptor =True ,
    detail_conv_type ="directional_fit_conv",
    stable_conv_type ="ir_thermal_fit_conv",
    )


def make_multiscale_fit_conv ():
    return AERModel (
    bridge_mode ="reliability",
    refiner_mode ="reliability",
    use_fit_conv =True ,
    use_dynamic_sample =True ,
    use_directional_fit_conv =True ,
    use_gate_descriptor =True ,
    detail_conv_type ="rgb_detail_fit_conv",
    stable_conv_type ="ir_thermal_fit_conv",
    )


def make_multiscale_fit_conv_seam ():
    return AERModel (
    bridge_mode ="reliability",
    refiner_mode ="reliability",
    use_fit_conv =True ,
    use_dynamic_sample =True ,
    use_directional_fit_conv =True ,
    use_gate_descriptor =True ,
    detail_conv_type ="rgb_detail_fit_conv",
    stable_conv_type ="ir_thermal_fit_conv",
    use_seam_suppression =True ,
    )


def make_multiscale_fit_conv_cmo ():
    return AERModel (
    bridge_mode ="reliability",
    refiner_mode ="reliability",
    use_fit_conv =True ,
    use_dynamic_sample =True ,
    use_directional_fit_conv =True ,
    use_gate_descriptor =True ,
    detail_conv_type ="rgb_detail_fit_conv",
    stable_conv_type ="ir_thermal_fit_conv",
    use_cmo_bridge =True ,
    )


def make_full_multiscale_fit_conv ():
    return AERModel (
    bridge_mode ="reliability",
    refiner_mode ="reliability",
    use_fit_conv =True ,
    use_dynamic_sample =True ,
    use_directional_fit_conv =True ,
    use_gate_descriptor =True ,
    use_reparam =True ,
    detail_conv_type ="rgb_detail_fit_conv",
    stable_conv_type ="ir_thermal_fit_conv",
    use_seam_suppression =True ,
    )


def make_enhanced_aer ():
    return AERModel (
    bridge_mode ="reliability",
    refiner_mode ="reliability",
    channels =(24 ,48 ,96 ,192 ),
    bottleneck_channels =384 ,
    dropout =0.1 ,
    use_fit_conv =True ,
    use_directional_fit_conv =True ,
    fit_conv_points =5 ,
    use_dynamic_sample =False ,
    detail_conv_type ="rgb_detail_fit_conv",
    stable_conv_type ="ir_thermal_fit_conv",
    use_seam_suppression =True ,
    fusion_mode ="conflict_guided",
    conflict_cue_channels =8 ,
    conflict_cue_weight =1.0 ,
    conflict_local_kernel =5 ,
    use_evidence_routing =True ,
    evidence_routing_levels =[4 ,3 ,2 ],
    use_event_trigger =True ,
    trigger_threshold =0.20 ,
    trigger_hard_inference =True ,
    trigger_block_size =2 ,
    use_prior_fit_conv =True ,
    prior_levels =[2 ,3 ,4 ],
    detail_prior_weight =0.75 ,
    stable_prior_weight =0.35 ,
    prior_cell_size =7 ,
    prior_hidden_channels =8 ,
    prior_offset_gate =False ,
    use_token_mixer =True ,
    token_mixer_insert ="bottleneck_only",
    token_mixer_grid =8 ,
    token_mixer_heads =4 ,
    token_mixer_mlp_ratio =1.5 ,
    token_mixer_residual_init =-3.0 ,
    use_refine_head =True ,
    refine_mid_dim =8 ,
    refine_residual_main_head =True ,
    refine_scale_init =-3.0 ,
    use_reparam =True ,
    deploy_reparam =False ,
    )


    # Public RAID-Net names are kept for configuration and visualization scripts.
    # The implementations above are the model implementations themselves; these
    # names only preserve the existing DIS/DLSC/SRA/HDR vocabulary at the boundary.
DualInspectionStream =AERModel 
DIS =AERModel 
DLSCConv2d =FiTConv2d 
DLSC =FiTConv2d 
SensorReliabilityArbiter =AERBlock 
EvidenceReliabilityArbiter =AERBlock 
SRA =AERBlock 
SRABlock =AERBlock 
ConflictAwareMaskFusion =ConflictGuidedFusionHead 
ConflictAwareFusionHead =ConflictGuidedFusionHead 
HierarchicalDefectRefinement =CrackLayerRefineBlock 
DefectLayerRefine =CrackLayerRefineBlock 
HDR =CrackLayerRefineBlock 


def make_dis ():
    """Compatibility factory for the existing ``DIS`` configuration name."""
    return AERModel (
    use_bridges =False ,
    bridge_mode ="plain",
    refiner_mode ="plain",
    fusion_mode ="late",
    )


def make_dis_calibrated ():
    """Compatibility factory for the full RAID-Net configuration."""
    return AERModel (
    channels =(24 ,48 ,96 ,192 ),
    bottleneck_channels =384 ,
    dropout =0.1 ,
    use_bridges =True ,
    bridge_mode ="plain",
    refiner_mode ="plain",
    fusion_mode ="conflict_guided",
    conflict_cue_channels =8 ,
    conflict_cue_weight =1.0 ,
    conflict_local_kernel =5 ,
    use_fit_conv =True ,
    use_dynamic_sample =False ,
    fit_conv_points =5 ,
    dysample_groups =4 ,
    use_directional_fit_conv =True ,
    detail_conv_type ="rgb_detail_fit_conv",
    stable_conv_type ="ir_thermal_fit_conv",
    use_evidence_routing =True ,
    use_event_trigger =True ,
    trigger_threshold =0.15 ,
    trigger_hard_inference =False ,
    trigger_block_size =1 ,
    evidence_routing_levels =[4 ,3 ,2 ],
    use_residual_calibration =True ,
    residual_calibration_insert =["aer"],
    residual_calibration_iters =4 ,
    residual_calibration_identity_bias =1.5 ,
    residual_calibration_eps =1.0e-6 ,
    use_crack_layer_refine =True ,
    crack_layer_refine_levels =[3 ],
    crack_layer_refine_mode ="semantic_gap",
    crack_layer_refine_mid_ratio =0.5 ,
    crack_layer_refine_scale_init =-3.0 ,
    crack_layer_refine_gate_bias =-1.0 ,
    crack_layer_refine_gap_weight =0.6 ,
    crack_layer_refine_semantic_detach =True ,
    crack_layer_refine_straight_suppress_weight =0.35 ,
    crack_layer_refine_max_scale =0.25 ,
    use_reparam =True ,
    deploy_reparam =False ,
    )


def build_backbone (cfg =None ):
    """Compatibility entry point used by older RAID-Net scripts."""
    return make_dis_calibrated ()
