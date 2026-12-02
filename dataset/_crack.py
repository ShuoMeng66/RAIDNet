"""Dual-modal RGB-T crack segmentation dataset loader."""

from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageFilter
import torch
from torch.utils.data import Dataset


IMAGE_EXTS = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]
RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
STABLE_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
STABLE_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)


def list_images(folder):
    files = []
    for ext in IMAGE_EXTS:
        files.extend(folder.rglob("*" + ext))
    return sorted(files)


def find_split_dirs(root, split):
    """Resolve paired visible, thermal, and mask directories for a dataset split.

    Supported layouts include:
      - ``root/<split>/{images,image,labels}``
      - ``root/<split>/{1_RGB,2_IR,labels}``
      - ``root/{images,image,labels}/<split>``
      - ``root/{1_RGB,2_IR,labels}/<split>``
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


def read_rgb(path, size):
    img = Image.open(path).convert("RGB").resize(size, Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def read_gray3(path, size):
    img = Image.open(path).convert("L").resize(size, Image.BILINEAR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    return np.repeat(arr[..., None], 3, axis=2)


def read_mask(path, size):
    img = Image.open(path).convert("L").resize(size, Image.NEAREST)
    arr = np.asarray(img, dtype=np.float32)
    return (arr > 127).astype(np.float32)


def low_frequency_clone(rgb):
    img = Image.fromarray(np.clip(rgb * 255.0, 0, 255).astype(np.uint8))
    img = img.filter(ImageFilter.GaussianBlur(radius=2.0))
    return np.asarray(img, dtype=np.float32) / 255.0


def normalize_rgb(x):
    return (x - RGB_MEAN) / RGB_STD


def normalize_stable(x):
    return (x - STABLE_MEAN) / STABLE_STD


def resize_array(arr, size, resample):
    if arr.ndim == 2:
        img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L")
        out = np.asarray(img.resize(size, resample), dtype=np.float32) / 255.0
        return out
    img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="RGB")
    return np.asarray(img.resize(size, resample), dtype=np.float32) / 255.0


def rotate_array(arr, degrees, resample):
    mode = "L" if arr.ndim == 2 else "RGB"
    img = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode=mode)
    rotated = img.rotate(degrees, resample=resample, fillcolor=0)
    return np.asarray(rotated, dtype=np.float32) / 255.0


def scale_crop_or_pad(detail, stable, mask, scale):
    h, w = mask.shape
    new_h = max(8, int(round(h * scale)))
    new_w = max(8, int(round(w * scale)))
    detail_s = resize_array(detail, (new_w, new_h), Image.BILINEAR)
    stable_s = resize_array(stable, (new_w, new_h), Image.BILINEAR)
    mask_s = resize_array(mask, (new_w, new_h), Image.NEAREST)

    if new_h >= h:
        top = random.randint(0, new_h - h)
        detail_s = detail_s[top : top + h]
        stable_s = stable_s[top : top + h]
        mask_s = mask_s[top : top + h]
    else:
        pad_top = random.randint(0, h - new_h)
        pad_bottom = h - new_h - pad_top
        detail_s = np.pad(detail_s, ((pad_top, pad_bottom), (0, 0), (0, 0)), mode="edge")
        stable_s = np.pad(stable_s, ((pad_top, pad_bottom), (0, 0), (0, 0)), mode="edge")
        mask_s = np.pad(mask_s, ((pad_top, pad_bottom), (0, 0)), mode="constant")

    if new_w >= w:
        left = random.randint(0, new_w - w)
        detail_s = detail_s[:, left : left + w]
        stable_s = stable_s[:, left : left + w]
        mask_s = mask_s[:, left : left + w]
    else:
        pad_left = random.randint(0, w - new_w)
        pad_right = w - new_w - pad_left
        detail_s = np.pad(detail_s, ((0, 0), (pad_left, pad_right), (0, 0)), mode="edge")
        stable_s = np.pad(stable_s, ((0, 0), (pad_left, pad_right), (0, 0)), mode="edge")
        mask_s = np.pad(mask_s, ((0, 0), (pad_left, pad_right)), mode="constant")

    return detail_s, stable_s, (mask_s > 0.5).astype(np.float32)


def low_frequency_field(h, w, strength):
    coarse = np.random.uniform(-strength, strength, size=(4, 4)).astype(np.float32)
    img = Image.fromarray(
        ((coarse + strength) / (2 * strength + 1e-6) * 255.0).astype(np.uint8),
        mode="L",
    )
    field = np.asarray(img.resize((w, h), Image.BILINEAR), dtype=np.float32) / 255.0
    return (field * 2.0 - 1.0) * strength


def apply_gamma(x, gamma_range):
    gamma = random.uniform(gamma_range[0], gamma_range[1])
    return np.clip(np.power(np.clip(x, 0, 1), gamma), 0, 1)


def add_thermal_blob(x, strength=0.12):
    h, w = x.shape[:2]
    cy = random.uniform(0, h - 1)
    cx = random.uniform(0, w - 1)
    radius = random.uniform(0.04, 0.12) * min(h, w)
    yy, xx = np.ogrid[:h, :w]
    blob = np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * radius * radius)).astype(
        np.float32
    )
    sign = 1.0 if random.random() < 0.5 else -1.0
    return np.clip(x + sign * strength * blob[..., None], 0, 1)


class DualModalCrackDataset(Dataset):
    """Paired RGB-thermal binary crack segmentation dataset."""

    def __init__(
        self,
        root,
        split="train",
        image_size=512,
        augment=False,
        normalize=True,
        max_samples=None,
        augment_cfg=None,
    ):
        self.root = Path(root)
        self.split = split
        self.image_size = (int(image_size), int(image_size))
        self.augment = augment
        self.normalize = normalize
        self.augment_cfg = augment_cfg or {}

        detail_dir, stable_dir, mask_dir = find_split_dirs(self.root, split)
        detail_map = {p.stem: p for p in list_images(detail_dir)}
        stable_map = {p.stem: p for p in list_images(stable_dir)} if stable_dir else {}
        mask_map = {p.stem: p for p in list_images(mask_dir)}

        ids = sorted(set(detail_map.keys()) & set(mask_map.keys()))
        if max_samples:
            ids = ids[: int(max_samples)]

        self.samples = []
        for image_id in ids:
            self.samples.append(
                {
                    "id": image_id,
                    "detail": detail_map[image_id],
                    "stable": stable_map.get(image_id),
                    "mask": mask_map[image_id],
                }
            )
        if not self.samples:
            raise RuntimeError(
                f"No paired samples found under {root} for split='{split}'."
            )

    def __len__(self):
        return len(self.samples)

    def augment_pair(self, detail, stable, mask):
        profile = self.augment_cfg.get("profile", "default")
        if random.random() < 0.5:
            detail = np.ascontiguousarray(np.fliplr(detail))
            stable = np.ascontiguousarray(np.fliplr(stable))
            mask = np.ascontiguousarray(np.fliplr(mask))
        if random.random() < 0.5:
            detail = np.ascontiguousarray(np.flipud(detail))
            stable = np.ascontiguousarray(np.flipud(stable))
            mask = np.ascontiguousarray(np.flipud(mask))

        if profile != "default":
            rotate_prob = self.augment_cfg.get(
                "rotate_prob", 0.25 if profile == "strong" else 0.10
            )
            if random.random() < rotate_prob:
                degrees = random.uniform(
                    -7.0 if profile == "strong" else -3.0,
                    7.0 if profile == "strong" else 3.0,
                )
                detail = rotate_array(detail, degrees, Image.BILINEAR)
                stable = rotate_array(stable, degrees, Image.BILINEAR)
                mask = rotate_array(mask, degrees, Image.NEAREST)
                mask = (mask > 0.5).astype(np.float32)

            scale_prob = self.augment_cfg.get(
                "scale_prob", 0.30 if profile == "strong" else 0.10
            )
            if random.random() < scale_prob:
                scale_range = self.augment_cfg.get(
                    "scale_range",
                    [0.90, 1.10] if profile == "strong" else [0.96, 1.04],
                )
                detail, stable, mask = scale_crop_or_pad(
                    detail,
                    stable,
                    mask,
                    random.uniform(scale_range[0], scale_range[1]),
                )

            detail = self.augment_detail(detail, profile)
            stable = self.augment_stable(stable, profile)
        return detail, stable, mask

    def augment_detail(self, detail, profile):
        if random.random() < (0.45 if profile == "strong" else 0.20):
            detail = apply_gamma(detail, self.augment_cfg.get("rgb_gamma", [0.85, 1.20]))
        if random.random() < (0.45 if profile == "strong" else 0.20):
            contrast = random.uniform(0.85, 1.15)
            brightness = random.uniform(-0.06, 0.06)
            mean = detail.mean(axis=(0, 1), keepdims=True)
            detail = np.clip((detail - mean) * contrast + mean + brightness, 0, 1)
        if random.random() < (0.35 if profile == "strong" else 0.10):
            h, w = detail.shape[:2]
            detail = np.clip(detail + low_frequency_field(h, w, 0.08)[..., None], 0, 1)
        if random.random() < (0.30 if profile == "strong" else 0.10):
            detail = np.clip(
                detail + np.random.normal(0, 0.015, size=detail.shape).astype(np.float32),
                0,
                1,
            )
        return detail

    def augment_stable(self, stable, profile):
        if random.random() < (0.45 if profile == "strong" else 0.20):
            stable = apply_gamma(stable, self.augment_cfg.get("ir_gamma", [0.85, 1.20]))
        if random.random() < (0.40 if profile == "strong" else 0.15):
            h, w = stable.shape[:2]
            stable = np.clip(stable + low_frequency_field(h, w, 0.10)[..., None], 0, 1)
        if random.random() < (0.35 if profile == "strong" else 0.10):
            stable = add_thermal_blob(stable, 0.12 if profile == "strong" else 0.06)
        if random.random() < (0.25 if profile == "strong" else 0.08):
            stable = np.clip(
                stable + np.random.normal(0, 0.012, size=stable.shape).astype(np.float32),
                0,
                1,
            )
        return stable

    def __getitem__(self, index):
        item = self.samples[index]
        detail = read_rgb(item["detail"], self.image_size)
        stable = (
            read_gray3(item["stable"], self.image_size)
            if item["stable"]
            else low_frequency_clone(detail)
        )
        mask = read_mask(item["mask"], self.image_size)

        if self.augment and self.split == "train":
            detail, stable, mask = self.augment_pair(detail, stable, mask)

        if self.normalize:
            detail = normalize_rgb(detail)
            stable = normalize_stable(stable)

        image = np.concatenate([detail, stable], axis=2).transpose(2, 0, 1)
        mask = mask[None, :, :]
        return {
            "image": torch.from_numpy(image).float(),
            "mask": torch.from_numpy(mask).float(),
            "image_id": item["id"],
            "index": index,
        }
