#!/usr/bin/env python3
"""Evaluate a pretrained RAIDNet checkpoint on a validation split.

Examples:
  python scripts/eval.py --ckpt Masonry/RAIDNet_best.pt --data data/crack900.yaml --device 0
  python scripts/eval.py --ckpt Asphalt/RAIDNet_best.pt --data data/crack448.yaml --device 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from dataset.dataloader import build_dataset
from model.model import build_raidnet, load_raid_state_dict
from train import load_cfg, merge_configs
from utils.eval_loop import evaluate_loader


def _resolve_device(raw: str | None) -> torch.device:
    if raw is None:
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    token = str(raw).strip()
    return torch.device(f"cuda:{token}" if token.isdigit() else token)


def _resolve_path(path: Path) -> Path:
    return path if path.is_absolute() else (_REPO / path).resolve()


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate RAIDNet checkpoint")
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO / "config" / "main" / "A4_full.yaml",
        help="Model configuration YAML (default: config/main/A4_full.yaml)",
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Dataset YAML (e.g., data/crack900.yaml or data/crack448.yaml)",
    )
    parser.add_argument(
        "--ckpt",
        type=Path,
        required=True,
        help="Path to pretrained checkpoint (.pt)",
    )
    parser.add_argument("--device", type=str, default=None, help="0 / cuda:0 / cpu")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--max-batches", type=int, default=0)
    parser.add_argument("--save-json", type=Path, default=None)
    args = parser.parse_args()

    device = _resolve_device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(f"CUDA requested ({device}) but is unavailable.")
        torch.cuda.set_device(device)

    method_cfg = load_cfg(_resolve_path(args.config))
    data_cfg = load_cfg(_resolve_path(args.data))
    cfg = merge_configs(method_cfg, data_cfg)
    cfg["dataset"]["root"] = str(_resolve_path(Path(cfg["dataset"]["root"])))

    if args.batch_size is not None:
        cfg["dataset"]["batch_size"] = int(args.batch_size)
    if args.workers is not None:
        cfg["dataset"]["num_workers"] = int(args.workers)

    val_ds = build_dataset(cfg, split="val")
    loader = DataLoader(
        val_ds,
        batch_size=int(cfg["dataset"].get("batch_size", 4)),
        shuffle=False,
        num_workers=int(cfg["dataset"].get("num_workers", 0)),
        pin_memory=device.type == "cuda",
    )

    model = build_raidnet(cfg, device=device)
    ckpt_path = _resolve_path(args.ckpt)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False, mmap=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    missing, unexpected = load_raid_state_dict(model, state, strict=True)
    del ckpt, state
    model.eval()

    eval_cfg = cfg.get("eval", {})
    threshold = (
        float(args.threshold)
        if args.threshold is not None
        else float(eval_cfg.get("threshold", 0.4))
    )
    metrics = evaluate_loader(
        model,
        loader,
        device=device,
        num_classes=int(cfg["dataset"].get("num_classes", 1)),
        threshold=threshold,
        max_batches=int(args.max_batches),
        selection_metric=str(eval_cfg.get("selection_metric", "mdice")),
    )

    summary = {
        "checkpoint": str(ckpt_path),
        "dataset": cfg["dataset"].get("name"),
        "samples": len(val_ds),
        "threshold": threshold,
        "missing_keys": len(missing),
        "unexpected_keys": len(unexpected),
        "mIoU (%)": round(metrics["val_miou"] * 100.0, 2),
        "mDice (%)": round(metrics["val_mdice"] * 100.0, 2),
        "Crack Dice (%)": round(metrics["val_dice_fg"] * 100.0, 2),
        "Crack IoU (%)": round(metrics["val_iou_fg"] * 100.0, 2),
        "Precision (%)": round(metrics["val_precision_fg"] * 100.0, 2),
        "Recall (%)": round(metrics["val_recall_fg"] * 100.0, 2),
        "Specificity (%)": round(metrics["val_recall_bg"] * 100.0, 2),
    }
    print(json.dumps(summary, indent=2))
    if args.save_json is not None:
        out_path = _resolve_path(args.save_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
