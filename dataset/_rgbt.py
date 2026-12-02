"""Flexible RGB–T semantic segmentation dataset loaders (PST900 / FMB).

Expected layout (override via root + folder names in config):

  <root>/
    train/  or  Train/
      rgb/ | visible/ | RGB/
      thermal/ | ir/ | Thermal/ | infrared/
      labels/ | Label/ | gt/
    test/ or val/ or Test/
      ...
"""

from __future__ import annotations 

from pathlib import Path 
from typing import Callable ,Dict ,List ,Optional ,Sequence ,Tuple 

import numpy as np 
import torch 
from PIL import Image 
from torch .utils .data import Dataset 


_RGB_NAMES =("rgb","RGB","visible","Visible","vi","image")
_IR_NAMES =("thermal","Thermal","ir","IR","t","T","infrared","Infrared","infrare")
_LB_NAMES =("labels","Labels","label","Label","gt","GT","mask","SegmentationLabel")

# Align with a stable dataset normalization → IR in [-1, 1]
_IR_MEAN =0.5 
_IR_STD =0.5 


def _find_subdir (parent :Path ,candidates :Sequence [str ])->Optional [Path ]:
    if not parent .exists ():
        return None 
    lower_map ={p .name .lower ():p for p in parent .iterdir ()if p .is_dir ()}
    for name in candidates :
        if name in lower_map :
            return lower_map [name ]
        if name .lower ()in lower_map :
            return lower_map [name .lower ()]
    return None 


def _list_images (folder :Path )->List [Path ]:
    exts ={".png",".jpg",".jpeg",".bmp",".tif",".tiff"}
    files =[p for p in sorted (folder .rglob ("*"))if p .suffix .lower ()in exts ]
    return files 


def resolve_split_dirs (root :Path ,split :str )->Tuple [Path ,Path ,Path ]:
    root =Path (root )
    split_dir =None 
    for cand in (split ,split .capitalize (),split .upper (),"Train"if split =="train"else split ):
        p =root /cand 
        if p .is_dir ():
            split_dir =p 
            break 
    if split_dir is None :
    # flat layout: root/rgb, root/thermal, root/labels
        split_dir =root 
    rgb =_find_subdir (split_dir ,_RGB_NAMES )
    ir =_find_subdir (split_dir ,_IR_NAMES )
    lb =_find_subdir (split_dir ,_LB_NAMES )
    if rgb is None or ir is None or lb is None :
        raise FileNotFoundError (
        f"Cannot resolve RGB/IR/label folders under {split_dir }. "
        f"Found dirs: {[p .name for p in split_dir .iterdir ()if p .is_dir ()]if split_dir .exists ()else []}"
        )
    return rgb ,ir ,lb 


def _stem_map (files :Sequence [Path ])->Dict [str ,Path ]:
    return {p .stem :p for p in files }


class RGBTSegDataset (Dataset ):
    """Generic paired RGB–T segmentation dataset."""

    def __init__ (
    self ,
    root :str ,
    split :str ="train",
    image_size :int =480 ,
    num_classes :int =9 ,
    transform :Optional [Callable ]=None ,
    ):
        self .root =Path (root )
        self .split =split 
        self .image_size =int (image_size )
        self .num_classes =int (num_classes )
        self .transform =transform 
        rgb_dir ,ir_dir ,lb_dir =resolve_split_dirs (self .root ,split )
        rgb_files =_list_images (rgb_dir )
        ir_map =_stem_map (_list_images (ir_dir ))
        lb_map =_stem_map (_list_images (lb_dir ))
        self .pairs :List [Tuple [Path ,Path ,Path ]]=[]
        for rp in rgb_files :
            stem =rp .stem 
            if stem in ir_map and stem in lb_map :
                self .pairs .append ((rp ,ir_map [stem ],lb_map [stem ]))
        if not self .pairs :
            raise RuntimeError (f"No matched RGB/IR/label triples under {self .root } split={split }")

    def __len__ (self )->int :
        return len (self .pairs )

    def _resize (self ,img :Image .Image ,nearest :bool =False )->Image .Image :
        return img .resize (
        (self .image_size ,self .image_size ),
        resample =Image .NEAREST if nearest else Image .BILINEAR ,
        )

    def __getitem__ (self ,idx :int )->Dict [str ,torch .Tensor ]:
        rp ,ip ,lp =self .pairs [idx ]
        rgb =self ._resize (Image .open (rp ).convert ("RGB"))
        ir_img =Image .open (ip ).convert ("L")
        ir_img =self ._resize (ir_img )
        label =self ._resize (Image .open (lp ),nearest =True )
        rgb_t =torch .from_numpy (np .asarray (rgb ).transpose (2 ,0 ,1 )).float ()/255.0 
        ir_np =np .asarray (ir_img ).astype (np .float32 )/255.0 
        ir_t =torch .from_numpy (ir_np )[None ].repeat (3 ,1 ,1 )
        # ImageNet RGB; IR = a stable normalization → [-1, 1]
        mean =torch .tensor ([0.485 ,0.456 ,0.406 ]).view (3 ,1 ,1 )
        std =torch .tensor ([0.229 ,0.224 ,0.225 ]).view (3 ,1 ,1 )
        rgb_t =(rgb_t -mean )/std 
        ir_t =(ir_t -_IR_MEAN )/_IR_STD 
        label_np =np .asarray (label )
        if label_np .ndim ==3 :
            label_np =label_np [...,0 ]
        mask =torch .from_numpy (label_np .astype (np .int64 ))
        image =torch .cat ([rgb_t ,ir_t ],dim =0 )
        return {"image":image ,"mask":mask ,"path":str (rp )}


def build_rgbt_dataset (name :str ,root :str ,split :str ,image_size :int ,num_classes :int )->RGBTSegDataset :
    name =name .lower ()
    defaults ={
    "pst900":(5 ,720 ),
    "fmb":(15 ,512 ),
    }
    if name in defaults :
        nc ,sug =defaults [name ]
        num_classes =num_classes or nc 
        image_size =image_size or sug 
    return RGBTSegDataset (root =root ,split =split ,image_size =image_size ,num_classes =num_classes )


__all__ =["RGBTSegDataset","build_rgbt_dataset","resolve_split_dirs"]
