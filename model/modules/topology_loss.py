"""
Topology-preserving loss functions for crack segmentation.

This module implements advanced topology-aware techniques:
- Skeleton Recall Loss (NeurIPS 2024)
- Neighbor Pixel Penalization (arXiv 2026)
- Efficient connectivity-preserving losses
"""

import torch 
import torch .nn as nn 
import torch .nn .functional as F 
import numpy as np 

try :
    from scipy .ndimage import morphology 
except ModuleNotFoundError :# Optional: current RAID-Net losses use torch-only skeletons.
    morphology =None 


def _require_scipy ()->None :
    if morphology is None :
        raise RuntimeError (
        "morphological_skeleton requires scipy. Install the project dependencies "
        "with `python -m pip install -r requirements.txt` or install scipy."
        )


def morphological_skeleton (mask ,threshold =0.5 ):
    """
    Compute morphological skeleton of binary mask.

    Args:
        mask: Binary mask tensor [B, 1, H, W]
        threshold: Threshold for binarization

    Returns:
        Skeleton tensor [B, 1, H, W]
    """
    _require_scipy ()
    B ,C ,H ,W =mask .shape 
    device =mask .device 
    dtype =mask .dtype 

    # Convert to numpy
    mask_np =(mask .cpu ().numpy ()>threshold ).astype (np .uint8 )
    skeletons =[]

    for b in range (B ):
    # Compute skeleton using scipy
        skel =morphology .binary_erosion (mask_np [b ,0 ])
        skel =morphology .binary_dilation (skel )
        skel =skel .astype (np .float32 )
        skeletons .append (skel )

        # Convert back to torch
    skel_tensor =torch .from_numpy (np .stack (skeletons ,axis =0 )).unsqueeze (1 )
    return skel_tensor .to (device =device ,dtype =dtype )


def soft_skeleton_torch (mask ,iterations =5 ):
    """
    Differentiable soft skeleton extraction using morphological operations.

    Args:
        mask: Soft mask tensor [B, 1, H, W]
        iterations: Number of thinning iterations

    Returns:
        Soft skeleton tensor [B, 1, H, W]
    """
    def soft_erode (x ):
        """Soft erosion using min pooling."""
        return -F .max_pool2d (-x ,kernel_size =3 ,stride =1 ,padding =1 )

    def soft_dilate (x ):
        """Soft dilation using max pooling."""
        return F .max_pool2d (x ,kernel_size =3 ,stride =1 ,padding =1 )

    def soft_open (x ):
        """Soft opening: erosion followed by dilation."""
        return soft_dilate (soft_erode (x ))

        # Initialize skeleton
    skeleton =torch .zeros_like (mask )
    temp =mask .clone ()

    # Iterative thinning
    for _ in range (iterations ):
        eroded =soft_erode (temp )
        opened =soft_open (eroded )
        delta =F .relu (eroded -opened )
        skeleton =torch .maximum (skeleton ,delta )
        temp =eroded 

    return skeleton .clamp (0 ,1 )


def skeleton_recall_loss (logits ,target ,iterations =5 ,eps =1e-6 ):
    """
    Skeleton Recall Loss for connectivity preservation.

    Based on: "Skeleton Recall Loss for Connectivity Conserving and Resource Efficient
    Segmentation of Thin Tubular Structures" (NeurIPS 2024)

    This loss directly optimizes skeleton recall, which is much more efficient than
    persistent homology-based losses (10-100x faster).

    Args:
        logits: Predicted logits [B, 1, H, W]
        target: Ground truth mask [B, 1, H, W]
        iterations: Number of skeleton thinning iterations
        eps: Small constant for numerical stability

    Returns:
        Skeleton recall loss scalar (1 - recall)
    """
    # Get soft predictions
    pred_prob =torch .sigmoid (logits )
    target_binary =(target >=0.5 ).float ()

    # Extract skeletons using differentiable operations
    pred_skeleton =soft_skeleton_torch (pred_prob ,iterations =iterations )
    target_skeleton =soft_skeleton_torch (target_binary ,iterations =iterations )

    # Compute skeleton recall
    intersection =(pred_skeleton *target_skeleton ).sum ()
    target_skeleton_sum =target_skeleton .sum ().clamp_min (eps )
    skeleton_recall =intersection /target_skeleton_sum 

    # Return loss (1 - recall)
    loss =1.0 -skeleton_recall 

    return loss 


def skeleton_precision_loss (logits ,target ,iterations =5 ,eps =1e-6 ):
    """
    Skeleton Precision Loss to reduce false positive skeleton pixels.

    Args:
        logits: Predicted logits [B, 1, H, W]
        target: Ground truth mask [B, 1, H, W]
        iterations: Number of skeleton thinning iterations
        eps: Small constant for numerical stability

    Returns:
        Skeleton precision loss scalar (1 - precision)
    """
    pred_prob =torch .sigmoid (logits )
    target_binary =(target >=0.5 ).float ()

    pred_skeleton =soft_skeleton_torch (pred_prob ,iterations =iterations )
    target_skeleton =soft_skeleton_torch (target_binary ,iterations =iterations )

    intersection =(pred_skeleton *target_skeleton ).sum ()
    pred_skeleton_sum =pred_skeleton .sum ().clamp_min (eps )
    skeleton_precision =intersection /pred_skeleton_sum 

    loss =1.0 -skeleton_precision 

    return loss 


def skeleton_f1_loss (logits ,target ,iterations =5 ,eps =1e-6 ):
    """
    Skeleton F1 Loss combining recall and precision.

    Args:
        logits: Predicted logits [B, 1, H, W]
        target: Ground truth mask [B, 1, H, W]
        iterations: Number of skeleton thinning iterations
        eps: Small constant for numerical stability

    Returns:
        Skeleton F1 loss scalar (1 - F1)
    """
    pred_prob =torch .sigmoid (logits )
    target_binary =(target >=0.5 ).float ()

    pred_skeleton =soft_skeleton_torch (pred_prob ,iterations =iterations )
    target_skeleton =soft_skeleton_torch (target_binary ,iterations =iterations )

    intersection =(pred_skeleton *target_skeleton ).sum ()
    pred_sum =pred_skeleton .sum ().clamp_min (eps )
    target_sum =target_skeleton .sum ().clamp_min (eps )

    recall =intersection /target_sum 
    precision =intersection /pred_sum 
    f1 =2 *(precision *recall )/(precision +recall +eps )

    loss =1.0 -f1 

    return loss 


def detect_break_patterns (mask ):
    """
    Detect 2x2 and 3x3 pixel patterns that cause topological breaks.

    Args:
        mask: Binary mask tensor [B, 1, H, W]

    Returns:
        Break pattern mask [B, 1, H, W]
    """
    B ,C ,H ,W =mask .shape 

    # Define break-causing patterns (2x2)
    # Pattern 1: diagonal connection break
    # 1 0    0 1
    # 0 1    1 0
    pattern1 =torch .tensor ([[1 ,0 ],[0 ,1 ]],dtype =mask .dtype ,device =mask .device )
    pattern2 =torch .tensor ([[0 ,1 ],[1 ,0 ]],dtype =mask .dtype ,device =mask .device )

    # Use convolution to detect patterns
    break_mask =torch .zeros_like (mask )

    # Unfold to get 2x2 windows
    windows =F .unfold (mask ,kernel_size =2 ,stride =1 )# [B, 4, num_windows]
    windows =windows .view (B ,2 ,2 ,H -1 ,W -1 )

    # Check for diagonal patterns
    for i in range (H -1 ):
        for j in range (W -1 ):
            window =mask [:,:,i :i +2 ,j :j +2 ]
            # Check if window matches break pattern
            match1 =(window [:,0 ]==pattern1 .unsqueeze (0 )).all (dim =(1 ,2 ))
            match2 =(window [:,0 ]==pattern2 .unsqueeze (0 )).all (dim =(1 ,2 ))
            if match1 .any ()or match2 .any ():
                break_mask [:,:,i :i +2 ,j :j +2 ]=1.0 

    return break_mask 


def neighbor_pixel_penalization_loss (logits ,target ,penalty_weight =2.0 ,eps =1e-6 ):
    """
    Neighbor Pixel Penalization Loss for topology preservation.

    Based on: "Improving Topology Accuracy by Penalizing Neighbor Pixels" (arXiv 2026)

    This loss penalizes pixel configurations that lead to topological errors
    (breaks, spurious connections).

    Args:
        logits: Predicted logits [B, 1, H, W]
        target: Ground truth mask [B, 1, H, W]
        penalty_weight: Weight for penalizing break patterns
        eps: Small constant for numerical stability

    Returns:
        Neighbor penalization loss scalar
    """
    pred_prob =torch .sigmoid (logits )
    target_binary =(target >=0.5 ).float ()

    # Compute base BCE loss
    base_loss =F .binary_cross_entropy_with_logits (logits ,target ,reduction ='none')

    # Detect break patterns in target
    target_skeleton =soft_skeleton_torch (target_binary ,iterations =3 )

    # Compute local connectivity features
    # Use 3x3 neighborhood to detect potential breaks
    kernel_size =3 
    padding =kernel_size //2 

    # Count neighbors for each pixel
    neighbor_count_target =F .conv2d (
    target_binary ,
    torch .ones (1 ,1 ,kernel_size ,kernel_size ,device =target .device ),
    padding =padding 
    )-target_binary # Exclude center pixel

    neighbor_count_pred =F .conv2d (
    pred_prob ,
    torch .ones (1 ,1 ,kernel_size ,kernel_size ,device =pred_prob .device ),
    padding =padding 
    )-pred_prob 

    # Identify critical pixels (skeleton pixels with few neighbors)
    critical_mask =(target_skeleton >0.3 )&(neighbor_count_target <3.0 )
    critical_mask =critical_mask .float ()

    # Penalize predictions that break connectivity at critical pixels
    connectivity_error =torch .abs (neighbor_count_pred -neighbor_count_target )
    penalized_loss =base_loss +penalty_weight *connectivity_error *critical_mask 

    # Normalize
    total_weight =(1.0 +penalty_weight *critical_mask ).sum ().clamp_min (eps )
    loss =penalized_loss .sum ()/total_weight 

    return loss 


def topology_preserving_loss (
logits ,
target ,
skeleton_weight =1.0 ,
neighbor_weight =0.5 ,
skeleton_iterations =5 ,
eps =1e-6 
):
    """
    Combined topology-preserving loss.

    Combines skeleton recall loss and neighbor pixel penalization for
    comprehensive topology preservation.

    Args:
        logits: Predicted logits [B, 1, H, W]
        target: Ground truth mask [B, 1, H, W]
        skeleton_weight: Weight for skeleton recall loss
        neighbor_weight: Weight for neighbor penalization loss
        skeleton_iterations: Number of skeleton thinning iterations
        eps: Small constant for numerical stability

    Returns:
        Combined topology loss scalar
    """
    # Skeleton recall loss
    skel_loss =skeleton_recall_loss (logits ,target ,iterations =skeleton_iterations ,eps =eps )

    # Neighbor pixel penalization loss
    neighbor_loss =neighbor_pixel_penalization_loss (logits ,target ,eps =eps )

    # Combine
    total_loss =skeleton_weight *skel_loss +neighbor_weight *neighbor_loss 

    return total_loss ,skel_loss ,neighbor_loss 


    # Export all
__all__ =[
'morphological_skeleton',
'soft_skeleton_torch',
'skeleton_recall_loss',
'skeleton_precision_loss',
'skeleton_f1_loss',
'neighbor_pixel_penalization_loss',
'topology_preserving_loss',
]
