"""RAID-Net dataloaders for binary RGB-T crack segmentation."""

from __future__ import annotations 

from typing import Any ,Dict 

from torch .utils .data import Dataset 

from dataset ._crack import DualModalCrackDataset 

_CRACK_NAMES ={"crack900","crack448","crack"}


def build_dataset (cfg :Dict [str ,Any ],split :str ="train")->Dataset :
    """Build dataset from merged train config ``dataset`` block."""
    ds_cfg =cfg .get ("dataset",cfg )
    name =str (ds_cfg .get ("name","crack900")).lower ()
    root =ds_cfg ["root"]
    image_size =int (ds_cfg .get ("image_size",512 ))
    split_key =f"split_{split }"
    if name in _CRACK_NAMES :
        split_name =ds_cfg .get (split_key ,ds_cfg .get ("train"if split =="train"else "val",split ))
        return DualModalCrackDataset (
        root =str (root ),
        split =split_name ,
        image_size =image_size ,
        augment =bool (ds_cfg .get ("augment",True ))and split =="train",
        )
    raise ValueError (
    f"Unsupported dataset name: {name }. "
    f"Expected one of {sorted (_CRACK_NAMES )}."
    )


__all__ =[
"DualModalCrackDataset",
"build_dataset",
]
