"""RAID-Net dataloaders (binary crack + RGB–T multiclass)."""

from __future__ import annotations

from typing import Any, Dict

from torch.utils.data import Dataset

from dataset._crack import DualModalCrackDataset
from dataset._rgbt import RGBTSegDataset, build_rgbt_dataset, resolve_split_dirs

_CRACK_NAMES = {"crack900", "crack448", "crack"}
_RGBT_NAMES = {"pst900", "fmb"}


def build_dataset(cfg: Dict[str, Any], split: str = "train") -> Dataset:
    """Build dataset from merged train config ``dataset`` block."""
    ds_cfg = cfg.get("dataset", cfg)
    name = str(ds_cfg.get("name", "crack900")).lower()
    root = ds_cfg["root"]
    image_size = int(ds_cfg.get("image_size", 512))
    split_key = f"split_{split}"
    if name in _CRACK_NAMES:
        split_name = ds_cfg.get(split_key, ds_cfg.get("train" if split == "train" else "val", split))
        return DualModalCrackDataset(
            root=str(root),
            split=split_name,
            image_size=image_size,
            augment=bool(ds_cfg.get("augment", True)) and split == "train",
        )
    if name in _RGBT_NAMES or name not in _CRACK_NAMES:
        nc = int(ds_cfg.get("num_classes") or cfg.get("tie", {}).get("num_classes", 5))
        default_val = "test" if split != "train" else "train"
        split_name = ds_cfg.get(split_key, ds_cfg.get("val" if split != "train" else "train", default_val))
        return build_rgbt_dataset(
            name=name,
            root=str(root),
            split=split_name,
            image_size=image_size,
            num_classes=nc,
        )
    raise ValueError(f"Unknown dataset name: {name}")


__all__ = [
    "DualModalCrackDataset",
    "RGBTSegDataset",
    "build_dataset",
    "build_rgbt_dataset",
    "resolve_split_dirs",
]
