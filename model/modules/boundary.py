"""
Boundary enhancement modules for improved edge detection in crack segmentation.

This module implements advanced boundary-aware techniques from recent literature:
- Distance-Weighted Boundary Loss
- Adaptive Boundary Refinement Module (Nature Scientific Reports 2025)
- Multi-directional edge detection with wavelet features
"""

import torch 
import torch .nn as nn 
import torch .nn .functional as F 
import numpy as np 

try :
    from scipy .ndimage import distance_transform_edt 
except ModuleNotFoundError :# Optional until a distance-based boundary target is used.
    distance_transform_edt =None 

from model .base import ConvBNAct 


def _require_scipy ()->None :
    if distance_transform_edt is None :
        raise RuntimeError (
        "This boundary target requires scipy. Install the project dependencies "
        "with `python -m pip install -r requirements.txt` or install scipy."
        )


def compute_distance_transform (mask ,normalize =True ):
    """
    Compute distance transform for boundary weighting.

    Args:
        mask: Binary mask tensor [B, 1, H, W]
        normalize: Whether to normalize distances to [0, 1]

    Returns:
        Distance map tensor [B, 1, H, W]
    """
    _require_scipy ()
    B ,C ,H ,W =mask .shape 
    device =mask .device 
    dtype =mask .dtype 

    # Convert to numpy for scipy distance transform
    mask_np =mask .cpu ().numpy ()
    dist_maps =[]

    for b in range (B ):
    # Get boundary mask
        boundary =mask_np [b ,0 ]
        boundary_binary =(boundary >0.5 ).astype (np .uint8 )

        # Compute distance transform
        if boundary_binary .sum ()>0 :
            dist =distance_transform_edt (1 -boundary_binary )
            if normalize :
                max_dist =dist .max ()
                if max_dist >0 :
                    dist =dist /max_dist 
        else :
            dist =np .zeros ((H ,W ),dtype =np .float32 )

        dist_maps .append (dist )

        # Convert back to torch
    dist_tensor =torch .from_numpy (np .stack (dist_maps ,axis =0 )).unsqueeze (1 )
    return dist_tensor .to (device =device ,dtype =dtype )


def distance_weighted_boundary_loss (
logits ,
target ,
alpha =2.0 ,
boundary_width =5 ,
eps =1e-6 
):
    """
    Distance-Weighted Boundary Loss with adaptive weighting.

    Based on: "Bridging Continuous Optimization and Binary Inference in Edge Detection"

    Args:
        logits: Predicted logits [B, 1, H, W]
        target: Ground truth mask [B, 1, H, W]
        alpha: Distance decay factor (higher = faster decay)
        boundary_width: Width of boundary region to focus on
        eps: Small constant for numerical stability

    Returns:
        Weighted boundary loss scalar
    """
    # Get boundary mask
    target_boundary =mask_boundary (target ,kernel_size =3 )

    # Expand boundary region
    if boundary_width >3 :
        target_boundary =F .max_pool2d (
        target_boundary ,
        kernel_size =boundary_width ,
        stride =1 ,
        padding =boundary_width //2 
        )

        # Compute distance transform
    dist_map =compute_distance_transform (target_boundary ,normalize =True )

    # Distance weight function: exp(-alpha * distance)
    dwf_weight =torch .exp (-alpha *dist_map )

    # Compute pixel-wise BCE
    pixel_bce =F .binary_cross_entropy_with_logits (logits ,target ,reduction ='none')

    # Apply distance weighting
    weighted_loss =pixel_bce *dwf_weight 

    # Normalize by total weight
    total_weight =dwf_weight .sum ().clamp_min (eps )
    loss =weighted_loss .sum ()/total_weight 

    return loss 


def mask_boundary (mask ,kernel_size =3 ):
    """Extract boundary from mask using morphological operations."""
    padding =kernel_size //2 
    dilated =F .max_pool2d (mask ,kernel_size =kernel_size ,stride =1 ,padding =padding )
    eroded =-F .max_pool2d (-mask ,kernel_size =kernel_size ,stride =1 ,padding =padding )
    return (dilated -eroded ).clamp (0 ,1 )


class AdaptiveBoundaryRefinementModule (nn .Module ):
    """
    Adaptive Boundary Refinement Module with multi-directional edge detection.

    Based on: "WA-NET: enhanced boundary-aware segmentation" (Nature Scientific Reports 2025)

    Features:
    - Independent edge detection branch
    - Multi-scale multi-directional feature extraction
    - Attention-guided fusion with main branch
    """

    def __init__ (
    self ,
    in_channels ,
    hidden_channels =64 ,
    num_directions =8 ,
    use_wavelet =True ,
    ):
        super ().__init__ ()
        self .in_channels =in_channels 
        self .hidden_channels =hidden_channels 
        self .num_directions =num_directions 
        self .use_wavelet =use_wavelet 

        # Edge detection branch
        self .edge_conv1 =nn .Sequential (
        nn .Conv2d (in_channels ,hidden_channels ,3 ,padding =1 ),
        nn .BatchNorm2d (hidden_channels ),
        nn .ReLU (inplace =True ),
        )

        self .edge_conv2 =nn .Sequential (
        nn .Conv2d (hidden_channels ,hidden_channels ,3 ,padding =1 ),
        nn .BatchNorm2d (hidden_channels ),
        nn .ReLU (inplace =True ),
        )

        # Multi-directional edge filters
        self .directional_convs =nn .ModuleList ([
        nn .Conv2d (hidden_channels ,hidden_channels //num_directions ,3 ,padding =1 )
        for _ in range (num_directions )
        ])

        # Wavelet-inspired multi-scale feature extraction
        if use_wavelet :
            self .wavelet_ll =nn .Conv2d (hidden_channels ,hidden_channels //4 ,3 ,padding =1 )
            self .wavelet_lh =nn .Conv2d (hidden_channels ,hidden_channels //4 ,3 ,padding =1 )
            self .wavelet_hl =nn .Conv2d (hidden_channels ,hidden_channels //4 ,3 ,padding =1 )
            self .wavelet_hh =nn .Conv2d (hidden_channels ,hidden_channels //4 ,3 ,padding =1 )
            wavelet_out_channels =hidden_channels 
        else :
            wavelet_out_channels =0 

            # Fusion module
        fusion_in_channels =hidden_channels +wavelet_out_channels 
        self .fusion =nn .Sequential (
        nn .Conv2d (fusion_in_channels ,hidden_channels ,1 ),
        nn .BatchNorm2d (hidden_channels ),
        nn .ReLU (inplace =True ),
        )

        # Attention gate
        self .attention =nn .Sequential (
        nn .Conv2d (hidden_channels +in_channels ,hidden_channels ,1 ),
        nn .BatchNorm2d (hidden_channels ),
        nn .ReLU (inplace =True ),
        nn .Conv2d (hidden_channels ,1 ,1 ),
        nn .Sigmoid (),
        )

        # Output projection
        self .output_proj =nn .Sequential (
        nn .Conv2d (in_channels +hidden_channels ,in_channels ,3 ,padding =1 ),
        nn .BatchNorm2d (in_channels ),
        nn .ReLU (inplace =True ),
        )

    def extract_wavelet_features (self ,x ):
        """Extract wavelet-inspired multi-scale features."""
        # Low-frequency (LL): average pooling
        ll =F .avg_pool2d (x ,2 ,2 )
        ll =F .interpolate (ll ,size =x .shape [2 :],mode ='bilinear',align_corners =False )
        ll =self .wavelet_ll (ll )

        # Horizontal high-frequency (LH)
        lh =x -F .avg_pool2d (x ,kernel_size =(1 ,3 ),stride =1 ,padding =(0 ,1 ))
        lh =self .wavelet_lh (lh )

        # Vertical high-frequency (HL)
        hl =x -F .avg_pool2d (x ,kernel_size =(3 ,1 ),stride =1 ,padding =(1 ,0 ))
        hl =self .wavelet_hl (hl )

        # Diagonal high-frequency (HH)
        hh =x -F .avg_pool2d (x ,kernel_size =3 ,stride =1 ,padding =1 )
        hh =self .wavelet_hh (hh )

        return torch .cat ([ll ,lh ,hl ,hh ],dim =1 )

    def forward (self ,x ):
        """
        Args:
            x: Input feature map [B, C, H, W]

        Returns:
            Refined feature map [B, C, H, W]
        """
        # Edge detection branch
        edge_feat =self .edge_conv1 (x )
        edge_feat =self .edge_conv2 (edge_feat )

        # Multi-directional edge detection
        directional_feats =[conv (edge_feat )for conv in self .directional_convs ]
        directional_feat =torch .cat (directional_feats ,dim =1 )

        # Wavelet features
        if self .use_wavelet :
            wavelet_feat =self .extract_wavelet_features (edge_feat )
            combined_feat =torch .cat ([directional_feat ,wavelet_feat ],dim =1 )
        else :
            combined_feat =directional_feat 

            # Fusion
        fused_feat =self .fusion (combined_feat )

        # Attention-guided refinement
        attention_input =torch .cat ([x ,fused_feat ],dim =1 )
        attention_weight =self .attention (attention_input )

        # Apply attention and combine with input
        refined_feat =fused_feat *attention_weight 
        output =self .output_proj (torch .cat ([x ,refined_feat ],dim =1 ))

        return output 


class BoundaryAwareHead (nn .Module ):
    """
    Boundary-aware segmentation head with explicit boundary prediction.

    Predicts both segmentation mask and boundary map, then fuses them.
    """

    def __init__ (
    self ,
    in_channels ,
    num_classes =1 ,
    boundary_channels =32 ,
    ):
        super ().__init__ ()

        # Main segmentation branch
        self .seg_head =nn .Sequential (
        nn .Conv2d (in_channels ,in_channels //2 ,3 ,padding =1 ),
        nn .BatchNorm2d (in_channels //2 ),
        nn .ReLU (inplace =True ),
        nn .Conv2d (in_channels //2 ,num_classes ,1 ),
        )

        # Boundary detection branch
        self .boundary_head =nn .Sequential (
        nn .Conv2d (in_channels ,boundary_channels ,3 ,padding =1 ),
        nn .BatchNorm2d (boundary_channels ),
        nn .ReLU (inplace =True ),
        nn .Conv2d (boundary_channels ,num_classes ,1 ),
        )

        # Fusion
        self .fusion =nn .Sequential (
        nn .Conv2d (num_classes *2 ,num_classes ,1 ),
        )

    def forward (self ,x ):
        """
        Args:
            x: Input feature map [B, C, H, W]

        Returns:
            seg_logits: Segmentation logits [B, 1, H, W]
            boundary_logits: Boundary logits [B, 1, H, W]
            fused_logits: Fused logits [B, 1, H, W]
        """
        seg_logits =self .seg_head (x )
        boundary_logits =self .boundary_head (x )

        # Fuse predictions
        fused_logits =self .fusion (torch .cat ([seg_logits ,boundary_logits ],dim =1 ))

        return seg_logits ,boundary_logits ,fused_logits 


def signed_distance_target (mask ,target_size =None ,trunc =16.0 ):
    """
    Build a normalized signed distance target from a binary crack mask.

    Negative values are inside crack regions, positive values are outside, and
    the zero level-set approximates the target contour.
    """
    _require_scipy ()
    if target_size is not None and tuple (mask .shape [-2 :])!=tuple (target_size ):
        mask =F .interpolate (mask .float (),size =target_size ,mode ="nearest")
    mask =(mask >=0.5 ).float ()
    mask_np =mask .detach ().cpu ().numpy ()
    trunc =max (float (trunc ),1.0 )
    sdf_maps =[]
    for b in range (mask_np .shape [0 ]):
        binary =(mask_np [b ,0 ]>0.5 ).astype (np .uint8 )
        if binary .any ():
            inside =distance_transform_edt (binary )
            outside =distance_transform_edt (1 -binary )
            sdf =outside -inside 
            sdf =np .clip (sdf ,-trunc ,trunc )/trunc 
        else :
            sdf =np .ones_like (binary ,dtype =np .float32 )
        sdf_maps .append (sdf .astype (np .float32 ))
    sdf =torch .from_numpy (np .stack (sdf_maps ,axis =0 )).unsqueeze (1 )
    return sdf .to (device =mask .device ,dtype =mask .dtype )


def contour_targets (mask ,target_size =None ,boundary_kernel =3 ,sdf_trunc =16.0 ):
    """Return downsampled contour mask and signed distance targets."""
    mask =(mask >=0.5 ).float ()
    boundary =mask_boundary (mask ,kernel_size =boundary_kernel )
    sdf_mask =mask 
    if target_size is not None and tuple (mask .shape [-2 :])!=tuple (target_size ):
        boundary =F .interpolate (boundary ,size =target_size ,mode ="area").clamp (0 ,1 )
        sdf_mask =F .interpolate (mask ,size =target_size ,mode ="area")
        sdf_mask =(sdf_mask >0.01 ).float ()
    sdf =signed_distance_target (sdf_mask ,target_size =None ,trunc =sdf_trunc )
    return boundary ,sdf 


class CrackContourPriorGate (nn .Module ):
    """
    Bottleneck-level contour prior gate for crack segmentation.

    The module uses fixed high-frequency cues from RGB/IR inputs plus bottleneck
    feature disagreement to predict a contour probability and an SDF-like field.
    These predictions drive conservative residual gates instead of replacing the
    base bottleneck representation.
    """

    def __init__ (
    self ,
    channels ,
    hidden_channels =None ,
    scale_init =-3.0 ,
    use_reparam =False ,
    deploy_reparam =False ,
    ):
        super ().__init__ ()
        hidden_channels =hidden_channels or max (channels //8 ,24 )
        self .cue_proj =ConvBNAct (3 ,hidden_channels ,kernel_size =3 )
        self .context =nn .Sequential (
        ConvBNAct (
        channels *3 +hidden_channels ,
        hidden_channels ,
        kernel_size =1 ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        ConvBNAct (
        hidden_channels ,
        hidden_channels ,
        kernel_size =3 ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        )
        self .boundary_head =nn .Conv2d (hidden_channels ,1 ,1 )
        self .sdf_head =nn .Conv2d (hidden_channels ,1 ,1 )
        self .detail_gate =nn .Sequential (
        nn .Conv2d (hidden_channels +3 ,hidden_channels ,3 ,padding =1 ,bias =False ),
        nn .BatchNorm2d (hidden_channels ),
        nn .GELU (),
        nn .Conv2d (hidden_channels ,1 ,1 ),
        nn .Sigmoid (),
        )
        self .stable_gate =nn .Sequential (
        nn .Conv2d (hidden_channels +3 ,hidden_channels ,3 ,padding =1 ,bias =False ),
        nn .BatchNorm2d (hidden_channels ),
        nn .GELU (),
        nn .Conv2d (hidden_channels ,1 ,1 ),
        nn .Sigmoid (),
        )
        self .detail_delta =nn .Sequential (
        ConvBNAct (
        channels ,
        channels ,
        kernel_size =3 ,
        groups =channels ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        ConvBNAct (
        channels ,
        channels ,
        kernel_size =1 ,
        act =False ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        )
        self .stable_delta =nn .Sequential (
        ConvBNAct (
        channels ,
        channels ,
        kernel_size =3 ,
        groups =channels ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        ConvBNAct (
        channels ,
        channels ,
        kernel_size =1 ,
        act =False ,
        use_reparam =use_reparam ,
        deploy =deploy_reparam ,
        ),
        )
        self .scale =nn .Parameter (torch .tensor (float (scale_init )))
        kernel =torch .tensor (
        [[0.0 ,1.0 ,0.0 ],[1.0 ,-4.0 ,1.0 ],[0.0 ,1.0 ,0.0 ]],
        dtype =torch .float32 ,
        ).view (1 ,1 ,3 ,3 )
        self .register_buffer ("laplacian_kernel",kernel ,persistent =False )

    def _edge_from_source (self ,source ,target_size ,ref ):
        if source is None :
            return ref .new_zeros (ref .shape [0 ],1 ,target_size [0 ],target_size [1 ])
        gray =source .mean (dim =1 ,keepdim =True )
        kernel =self .laplacian_kernel .to (device =source .device ,dtype =source .dtype )
        edge =F .conv2d (F .pad (gray ,(1 ,1 ,1 ,1 ),mode ="replicate"),kernel ).abs ()
        denom =edge .flatten (2 ).amax (dim =2 ).view (edge .shape [0 ],1 ,1 ,1 ).clamp_min (1e-6 )
        edge =edge /denom 
        if tuple (edge .shape [-2 :])!=tuple (target_size ):
            edge =F .interpolate (edge ,size =target_size ,mode ="bilinear",align_corners =False )
        return edge .to (device =ref .device ,dtype =ref .dtype )

    def make_cue (self ,detail_source ,stable_source ,target_size ,ref ):
        detail_edge =self ._edge_from_source (detail_source ,target_size ,ref )
        stable_edge =self ._edge_from_source (stable_source ,target_size ,ref )
        shared_edge =torch .maximum (detail_edge ,stable_edge )
        return torch .cat ([detail_edge ,stable_edge ,shared_edge ],dim =1 )

    def forward (self ,detail_feat ,stable_feat ,detail_source =None ,stable_source =None ,cue =None ):
        target_size =detail_feat .shape [-2 :]
        if cue is None :
            cue =self .make_cue (detail_source ,stable_source ,target_size ,detail_feat )
        elif tuple (cue .shape [-2 :])!=tuple (target_size ):
            cue =F .interpolate (cue ,size =target_size ,mode ="bilinear",align_corners =False )
        cue =cue .to (device =detail_feat .device ,dtype =detail_feat .dtype )
        if cue .shape [1 ]==1 :
            cue =cue .repeat (1 ,3 ,1 ,1 )
        elif cue .shape [1 ]==2 :
            cue =torch .cat ([cue ,torch .maximum (cue [:,0 :1 ],cue [:,1 :2 ])],dim =1 )
        elif cue .shape [1 ]>3 :
            cue =cue [:,:3 ]

        cue_embed =self .cue_proj (cue )
        disagreement =(detail_feat -stable_feat ).abs ()
        context =self .context (torch .cat ([detail_feat ,stable_feat ,disagreement ,cue_embed ],dim =1 ))
        boundary_logits =self .boundary_head (context )
        sdf_pred =self .sdf_head (context )
        boundary_prob =torch .sigmoid (boundary_logits )
        sdf_hint =torch .tanh (sdf_pred )
        detail_gate =self .detail_gate (torch .cat ([context ,boundary_prob ,sdf_hint ,cue [:,0 :1 ]],dim =1 ))
        stable_gate =self .stable_gate (torch .cat ([context ,boundary_prob ,sdf_hint ,cue [:,1 :2 ]],dim =1 ))
        scale =torch .sigmoid (self .scale )
        detail_out =detail_feat +scale *detail_gate *self .detail_delta (detail_feat )
        stable_out =stable_feat +scale *stable_gate *self .stable_delta (stable_feat )
        aux ={
        "boundary_logits":boundary_logits ,
        "sdf":sdf_pred ,
        "stats":{
        "level":"bottleneck",
        "detail_gate_mean":detail_gate .detach ().mean (),
        "stable_gate_mean":stable_gate .detach ().mean (),
        "boundary_prob_mean":boundary_prob .detach ().mean (),
        "sdf_abs_mean":sdf_hint .detach ().abs ().mean (),
        "edge_cue_mean":cue .detach ().mean (),
        "scale":scale .detach (),
        },
        }
        return detail_out ,stable_out ,aux 


        # Export all
__all__ =[
'compute_distance_transform',
'distance_weighted_boundary_loss',
'mask_boundary',
'signed_distance_target',
'contour_targets',
'AdaptiveBoundaryRefinementModule',
'BoundaryAwareHead',
'CrackContourPriorGate',
]
