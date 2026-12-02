#!/usr/bin/env python3
"""Convert the raw asphalt pavement RGB-T crack dataset (Crack448) to repository layout.

Raw layout:
  <source>/
    01-Visible images/
    02-Infrared images/
    04-Ground truth/
    03-Fusion(50IRT) images/   # ignored

Output layout:
  <output>/
    train/images/   # RGB (visible)
    train/image/    # thermal infrared
    train/labels/   # binary crack masks
    val/images/
    val/image/
    val/labels/

Example:
  python scripts/prepare_crack448_repo_format.py \
    --source /path/to/raw_crack448 \
    --output data/crack448
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def list_images(folder: Path) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS:
            out[path.stem] = path
    return out


def find_subdir(root: Path, keywords: tuple[str, ...]) -> Path | None:
    if not root.is_dir():
        return None
    for child in sorted(root.iterdir()):
        if not child.is_dir():
            continue
        name = child.name.lower()
        if all(k.lower() in name for k in keywords):
            return child
    return None


def resolve_raw_dirs(source: Path) -> tuple[Path, Path, Path]:
    rgb = find_subdir(source, ("visible",)) or find_subdir(source, ("01", "visible"))
    ir = find_subdir(source, ("infrared",)) or find_subdir(source, ("02", "infrared"))
    gt = find_subdir(source, ("ground", "truth")) or find_subdir(
        source, ("04", "ground")
    )

    if rgb is None:
        rgb = source / "01-Visible images"
    if ir is None:
        ir = source / "02-Infrared images"
    if gt is None:
        gt = source / "04-Ground truth"

    missing = [p for p in (rgb, ir, gt) if not p.is_dir()]
    if missing:
        raise FileNotFoundError(
            "Could not locate RGB / IR / label folders under %s. Missing: %s"
            % (source, ", ".join(str(p) for p in missing))
        )
    return rgb, ir, gt


def copy_or_link(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    if mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        shutil.copy2(src, dst)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--source", type=Path, required=True, help="Raw Crack448 dataset root"
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Target output directory (e.g., data/crack448)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.20,
        help="Validation split ratio (default 0.20)",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--copy-mode", choices=["copy", "symlink"], default="copy")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    source = args.source.expanduser().resolve()
    output = args.output.expanduser().resolve()
    rgb_dir, ir_dir, gt_dir = resolve_raw_dirs(source)

    rgb_map = list_images(rgb_dir)
    ir_map = list_images(ir_dir)
    gt_map = list_images(gt_dir)

    ids = sorted(set(rgb_map.keys()) & set(ir_map.keys()) & set(gt_map.keys()))
    if not ids:
        raise RuntimeError(f"No paired RGB/IR/label samples found under {source}")

    rng = random.Random(args.seed)
    rng.shuffle(ids)
    n_val = max(1, int(round(len(ids) * args.val_ratio)))
    val_ids = set(ids[:n_val])
    train_ids = ids[n_val:]

    manifest = {
        "source": str(source),
        "output": str(output),
        "rgb_dir": str(rgb_dir),
        "ir_dir": str(ir_dir),
        "gt_dir": str(gt_dir),
        "total": len(ids),
        "train": len(train_ids),
        "val": len(val_ids),
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "train_ids": train_ids,
        "val_ids": sorted(val_ids),
    }

    if args.dry_run:
        print(
            json.dumps(
                {k: manifest[k] for k in manifest if k not in ("train_ids", "val_ids")},
                indent=2,
            )
        )
        print("sample ids:", ids[:5])
        return 0

    if output.exists():
        shutil.rmtree(output)

    for split_name, split_ids in ("train", train_ids), ("val", sorted(val_ids)):
        for image_id in split_ids:
            ext_rgb = rgb_map[image_id].suffix
            ext_ir = ir_map[image_id].suffix
            ext_gt = gt_map[image_id].suffix
            copy_or_link(
                rgb_map[image_id],
                output / split_name / "images" / f"{image_id}{ext_rgb}",
                args.copy_mode,
            )
            copy_or_link(
                ir_map[image_id],
                output / split_name / "image" / f"{image_id}{ext_ir}",
                args.copy_mode,
            )
            copy_or_link(
                gt_map[image_id],
                output / split_name / "labels" / f"{image_id}{ext_gt}",
                args.copy_mode,
            )

    manifest_path = output / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Prepared {len(ids)} samples -> {output}")
    print(f"  train: {len(train_ids)}  val: {len(val_ids)}")
    print(f"  manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
