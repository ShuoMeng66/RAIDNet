"""Paired RGB-thermal (RGB-T) crack segmentation dataset and dataloader builder."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any, Dict

import numpy as np
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
STABLE_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
STABLE_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)


def list_images(folder: Path) -> list[Path]:
    files: list[Path] = []
    for ext in IMAGE_EXTS:
        files.extend(folder.rglob("*" + ext))
    return sorted(files)


def find_split_dirs(root: Path | str, split: str) -> tuple[Path, Path | None, Path]:
    """Locate paired visible, thermal, and binary mask directories for a split.

    Supports both ``<root>/<split>/{1_RGB,2_IR,labels}`` / ``{images,image,labels}``
    and ``<root>/{1_RGB,2_IR,labels}/<split>`` / ``{images,image,labels}/<split>``.
    """
    root = Path(root)
    candidates = [
        (root / split / "images", root / split / "image", root / split / "labels"),
        (root / split / "images", root / split / "ir", root / split / "labels"),
        (root / split / "rgb", root / split / "ir", root / split / "labels"),
        (root / split / "1_RGB", root / split / "2_IR", root / split / "labels"),
        (root / "images" / split, root / "image" / split, root / "labels" / split),
        (root / "rgb" / split, root / "ir" / split, root / "labels" / split),
        (root / "1_RGB" / split, root / "2_IR" / split, root / "labels" / split),
        (root / "images", root / "image", root / "labels"),
        (root / "1_RGB", root / "2_IR", root / "labels"),
    ]
    for detail_dir, stable_dir, mask_dir in candidates:
        if detail_dir.exists() and mask_dir.exists():
            return detail_dir, stable_dir if stable_dir.exists() else None, mask_dir
    raise RuntimeError(
        f"Dataset split directory not found under {root} (expected images/image/labels or 1_RGB/2_IR/labels)."
    )


def read_rgb(path: Path | str, size: tuple[int, int]) -> np.ndarray:
    img = Image.open(path).convert("RGB").resize(size, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def read_gray3(path: Path | str, size: tuple[int, int]) -> np.ndarray:
    img = Image.open(path).convert("L").resize(size, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.repeat(arr[..., None], 3, axis=2)


def read_mask(path: Path | str, size: tuple[int, int]) -> np.ndarray:
    img = Image.open(path).convert("L").resize(size, Image.NEAREST)
    arr = np.asarray(img, dtype=np.float32)
    return (arr > 127).astype(np.float32)


def normalize_rgb(x: np.ndarray) -> np.ndarray:
    return (x - RGB_MEAN) / RGB_STD


def normalize_stable(x: np.ndarray) -> np.ndarray:
    return (x - STABLE_MEAN) / STABLE_STD


def _low_frequency_clone(rgb: np.ndarray) -> np.ndarray:
    img = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(radius=2.0))
    return np.asarray(img, dtype=np.float32) / 255.0


class DualModalCrackDataset(Dataset):
    """Paired RGB-thermal binary crack segmentation dataset (Crack900 & Crack448)."""

    def __init__(
        self,
        root: Path | str,
        split: str = "train",
        image_size: int = 512,
        augment: bool = False,
        normalize: bool = True,
        max_samples: int | None = None,
    ):
        self.root = Path(root)
        self.split = split
        self.image_size = (int(image_size), int(image_size))
        self.augment = bool(augment)
        self.normalize = bool(normalize)

        detail_dir, stable_dir, mask_dir = find_split_dirs(self.root, split)
        detail_map = {p.stem: p for p in list_images(detail_dir)}
        stable_map = {p.stem: p for p in list_images(stable_dir)} if stable_dir else {}
        mask_map = {p.stem: p for p in list_images(mask_dir)}

        ids = sorted(set(detail_map.keys()) & set(mask_map.keys()))
        if max_samples:
            ids = ids[: int(max_samples)]

        self.samples = [
            {
                "id": image_id,
                "detail": detail_map[image_id],
                "stable": stable_map.get(image_id),
                "mask": mask_map[image_id],
            }
            for image_id in ids
        ]
        if not self.samples:
            raise RuntimeError(
                f"No paired samples found under {root} for split='{split}'."
            )

    def __len__(self) -> int:
        return len(self.samples)

    @staticmethod
    def _augment_pair(
        detail: np.ndarray, stable: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if random.random() < 0.5:
            detail = np.ascontiguousarray(np.fliplr(detail))
            stable = np.ascontiguousarray(np.fliplr(stable))
            mask = np.ascontiguousarray(np.fliplr(mask))
        if random.random() < 0.5:
            detail = np.ascontiguousarray(np.flipud(detail))
            stable = np.ascontiguousarray(np.flipud(stable))
            mask = np.ascontiguousarray(np.flipud(mask))
        return detail, stable, mask

    def __getitem__(self, index: int) -> dict[str, Any]:
        item = self.samples[index]
        detail = read_rgb(item["detail"], self.image_size)
        stable = (
            read_gray3(item["stable"], self.image_size)
            if item["stable"]
            else _low_frequency_clone(detail)
        )
        mask = read_mask(item["mask"], self.image_size)

        if self.augment and self.split == "train":
            detail, stable, mask = self._augment_pair(detail, stable, mask)

        if self.normalize:
            detail = normalize_rgb(detail)
            stable = normalize_stable(stable)

        image = np.concatenate([detail, stable], axis=2).transpose(2, 0, 1)
        return {
            "image": torch.from_numpy(image).float(),
            "mask": torch.from_numpy(mask[None, :, :]).float(),
            "image_id": item["id"],
            "index": index,
        }


def build_dataset(cfg: Dict[str, Any], split: str = "train") -> DualModalCrackDataset:
    """Build a ``DualModalCrackDataset`` from a dataset configuration dictionary."""
    ds_cfg = cfg.get("dataset", cfg)
    name = str(ds_cfg.get("name", "crack900")).lower()
    if name not in {"crack900", "crack448", "crack"}:
        raise ValueError(
            f"Unsupported dataset '{name}'. Expected 'crack900' or 'crack448'."
        )
    split_name = ds_cfg.get(
        f"split_{split}", ds_cfg.get("train" if split == "train" else "val", split)
    )
    return DualModalCrackDataset(
        root=ds_cfg["root"],
        split=split_name,
        image_size=int(ds_cfg.get("image_size", ds_cfg.get("imgsz", 512))),
        augment=bool(ds_cfg.get("augment", True)) and split == "train",
    )


__all__ = [
    "DualModalCrackDataset",
    "build_dataset",
    "find_split_dirs",
    "list_images",
    "normalize_rgb",
    "normalize_stable",
    "read_gray3",
    "read_mask",
    "read_rgb",
]
