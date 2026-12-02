"""Segmentation losses for RAID-Net."""

from __future__ import annotations 

import torch 
import torch .nn .functional as F 


def dice_loss_binary (logits :torch .Tensor ,mask :torch .Tensor ,eps :float =1e-6 )->torch .Tensor :
    prob =torch .sigmoid (logits )
    num =2 *(prob *mask ).sum (dim =(2 ,3 ))
    den =prob .sum (dim =(2 ,3 ))+mask .sum (dim =(2 ,3 ))+eps 
    return 1.0 -(num /den ).mean ()


def bce_dice_binary (logits :torch .Tensor ,mask :torch .Tensor )->torch .Tensor :
    return F .binary_cross_entropy_with_logits (logits ,mask )+dice_loss_binary (logits ,mask )


def ce_dice_multiclass (
logits :torch .Tensor ,
mask :torch .Tensor ,
num_classes :int ,
ignore_index :int =255 ,
)->torch .Tensor :
    ce =F .cross_entropy (logits ,mask .long (),ignore_index =ignore_index )
    valid =mask !=ignore_index 
    if valid .any ():
        m =mask .clone ()
        m [~valid ]=0 
        prob =torch .softmax (logits ,dim =1 )
        oh =F .one_hot (m .long ().clamp (0 ,num_classes -1 ),num_classes ).permute (0 ,3 ,1 ,2 ).float ()
        vh =valid .unsqueeze (1 ).float ()
        prob =prob *vh 
        oh =oh *vh 
        dims =(0 ,2 ,3 )
        inter =(prob *oh ).sum (dims )
        den =prob .sum (dims )+oh .sum (dims )+1e-6 
        dice =1.0 -(2 *inter /den ).mean ()
    else :
        dice =logits .new_tensor (0.0 )
    return ce +dice 


__all__ =["dice_loss_binary","bce_dice_binary","ce_dice_multiclass"]
