#!/usr/bin/env python3
"""Prepare the raw asphalt pavement RGB-T dataset (Crack448) into train/val splits.

Example:
  python scripts/prepare_crack448.py --source /path/to/raw_crack448 --output data/crack448
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def _list_images(folder: Path) -> dict[str, Path]:
    return {
        p.stem: p
        for p in sorted(folder.rglob("*"))
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }


def _find_subdir(root: Path, keywords: tuple[str, ...]) -> Path | None:
    if not root.is_dir():
        return None
    for child in sorted(root.iterdir()):
        if child.is_dir() and all(k.lower() in child.name.lower() for k in keywords):
            return child
    return None


def _resolve_raw_dirs(source: Path) -> tuple[Path, Path, Path]:
    rgb = _find_subdir(source, ("visible",)) or source / "01-Visible images"
    ir = _find_subdir(source, ("infrared",)) or source / "02-Infrared images"
    gt = _find_subdir(source, ("ground", "truth")) or source / "04-Ground truth"
    missing = [p for p in (rgb, ir, gt) if not p.is_dir()]
    if missing:
        raise FileNotFoundError(f"Missing raw Crack448 folders: {missing}")
    return rgb, ir, gt


def _copy_or_link(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare Crack448 train/val folders")
    parser.add_argument("--source", type=Path, required=True, help="Raw Crack448 root")
    parser.add_argument("--output", type=Path, required=True, help="Target root (data/crack448)")
    parser.add_argument("--val-ratio", type=float, default=0.20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-mode", choices=["copy", "symlink"], default="copy")
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    rgb_dir, ir_dir, gt_dir = _resolve_raw_dirs(source)

    rgb_map, ir_map, gt_map = _list_images(rgb_dir), _list_images(ir_dir), _list_images(gt_dir)
    ids = sorted(set(rgb_map) & set(ir_map) & set(gt_map))
    if not ids:
        raise RuntimeError(f"No paired RGB/IR/label samples found under {source}")

    rng = random.Random(args.seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * args.val_ratio)))
    val_ids, train_ids = sorted(ids[:n_val]), ids[n_val:]

    if output.exists():
        shutil.rmtree(output)

    for split_name, split_ids in (("train", train_ids), ("val", val_ids)):
        for image_id in split_ids:
            _copy_or_link(
                rgb_map[image_id],
                output / split_name / "images" / f"{image_id}{rgb_map[image_id].suffix}",
                args.copy_mode,
            )
            _copy_or_link(
                ir_map[image_id],
                output / split_name / "image" / f"{image_id}{ir_map[image_id].suffix}",
                args.copy_mode,
            )
            _copy_or_link(
                gt_map[image_id],
                output / split_name / "labels" / f"{image_id}{gt_map[image_id].suffix}",
                args.copy_mode,
            )

    (output / "split_manifest.json").write_text(
        json.dumps({"total": len(ids), "train": len(train_ids), "val": len(val_ids), "seed": args.seed}, indent=2)
        + "\n",
        encoding="utf-8",
    )
    print(f"Prepared {len(ids)} samples -> {output} (train={len(train_ids)}, val={len(val_ids)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
