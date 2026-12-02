"""Train RAIDNet (single-GPU or torchrun DistributedDataParallel).

Examples:
  python train.py --config config/RAIDNet.yaml --data data/crack900.yaml --device 0

  CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29501 \
    train.py --config config/RAIDNet.yaml --data data/crack900.yaml
"""

from __future__ import annotations

import argparse
import copy
import csv
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.distributed as dist
import yaml
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

_REPO = Path(__file__).resolve().parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from dataset.dataloader import build_dataset
from model.model import build_raidnet
from utils.augment import BatchAugmentor
from utils.loss import OHMLoss
from utils.metrics import better_score, evaluate_loader

_CSV_FIELDS = (
    "epoch",
    "step",
    "loss",
    "lr",
    "time_sec",
    "val_mdice",
    "val_miou",
    "val_dice_fg",
    "val_iou_fg",
    "is_best",
)


class CsvLogger:
    """Append-only training log written to ``train_log.csv``."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._t0 = time.perf_counter()
        write_header = not self.path.is_file() or self.path.stat().st_size == 0
        self._fp = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(
            self._fp, fieldnames=_CSV_FIELDS, extrasaction="ignore"
        )
        if write_header:
            self._writer.writeheader()
            self._fp.flush()

    def log(self, *, epoch: int, step: int, loss: float, lr: float, **extra) -> None:
        row: Dict[str, Any] = {
            "epoch": int(epoch),
            "step": int(step),
            "loss": f"{float(loss):.6f}",
            "lr": f"{float(lr):.8e}",
            "time_sec": f"{time.perf_counter() - self._t0:.3f}",
        }
        for k, v in extra.items():
            if k in _CSV_FIELDS and v is not None:
                row[k] = f"{float(v):.6f}" if isinstance(v, float) else v
        self._writer.writerow(row)
        self._fp.flush()

    def close(self) -> None:
        self._fp.close()


def load_cfg(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: Dict[str, Any], overlay: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base) if base else {}
    for k, v in (overlay or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def merge_configs(model_cfg: dict, data_raw: dict | None) -> dict:
    raw = dict(data_raw or {})
    if "path" in raw or "nc" in raw:
        ds = {
            "name": raw.get("name", "crack900"),
            "root": raw.get("path", "data/crack900"),
            "split_train": raw.get("train", "train"),
            "split_val": raw.get("val", "val"),
            "image_size": int(raw.get("imgsz", 512)),
            "batch_size": int(raw.get("batch", 4)),
            "num_workers": int(raw.get("workers", 4)),
        }
        data_cfg = {"dataset": ds}
    else:
        data_cfg = raw
    return deep_merge(data_cfg, model_cfg or {})


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if isinstance(model, DDP) else model


def save_ckpt(
    path: Path,
    model: torch.nn.Module,
    cfg: dict,
    opt: torch.optim.Optimizer,
    epoch: int,
    step: int,
    metrics: Optional[dict] = None,
) -> None:
    torch.save(
        {
            "model": unwrap_model(model).state_dict(),
            "optimizer": opt.state_dict(),
            "cfg": cfg,
            "epoch": epoch,
            "step": step,
            "metrics": metrics or {},
        },
        path,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train RAIDNet")
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO / "config" / "RAIDNet.yaml",
        help="Model configuration YAML (default: config/RAIDNet.yaml)",
    )
    parser.add_argument("--data", type=Path, default=None, help="Dataset YAML under data/")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None, help="0 / cuda:0 / cpu")
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--smoke", action="store_true", help="Run synthetic sanity step")
    parser.add_argument(
        "--local-rank", "--local_rank", type=int, default=None, dest="local_rank"
    )
    args = parser.parse_args()

    cfg = merge_configs(
        load_cfg(args.config), load_cfg(args.data) if args.data else None
    )
    train_cfg = cfg.setdefault("train", {})
    eval_cfg = cfg.setdefault("eval", {})
    if args.epochs is not None:
        train_cfg["epochs"] = int(args.epochs)
    if args.seed is not None:
        train_cfg["seed"] = int(args.seed)

    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = (
        args.local_rank
        if args.local_rank is not None
        else int(os.environ.get("LOCAL_RANK", "0"))
    )
    ddp = world > 1
    is_main = (not ddp) or rank == 0

    seed = int(train_cfg.get("seed", 42))
    set_seed(seed + rank)

    if ddp:
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
        dist.init_process_group(backend="nccl")
    elif args.device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        token = str(args.device).strip()
        device = torch.device(f"cuda:{token}" if token.isdigit() else token)
        if device.type == "cuda":
            torch.cuda.set_device(device)

    out_dir = Path(
        args.output_dir
        or ("experiments/smoke" if args.smoke else train_cfg.get("output_dir", "experiments/raidnet"))
    )
    if not out_dir.is_absolute():
        out_dir = (_REPO / out_dir).resolve()
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[train] device={device} ddp={ddp} world={world} out={out_dir}")

    model = build_raidnet(cfg, device=device)
    model.train()
    if ddp:
        model = DDP(
            model,
            device_ids=[local_rank],
            output_device=local_rank,
            find_unused_parameters=True,
        )

    opt = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 1e-4)),
    )
    criterion = OHMLoss(train_cfg.get("ohm", {"enable": True, "keep_ratio": 0.25}))
    aug_cfg = train_cfg.get("augment", True)
    batch_aug = None if aug_cfg is False else BatchAugmentor(aug_cfg if isinstance(aug_cfg, dict) else {})
    csv_log = CsvLogger(out_dir / "train_log.csv") if is_main else None

    try:
        if args.smoke:
            steps = max(args.max_steps, 2)
            for step in range(1, steps + 1):
                x = torch.randn(1, 6, 64, 64, device=device)
                y = (torch.rand(1, 1, 64, 64, device=device) > 0.85).float()
                if batch_aug is not None:
                    x, y = batch_aug(x, y)
                loss = criterion(model(x), y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                if is_main:
                    print(f"[smoke] step={step} loss={float(loss.detach()):.4f}", flush=True)
            return

        if "dataset" not in cfg or "root" not in cfg["dataset"]:
            raise SystemExit("Pass --data data/crack900.yaml or data/crack448.yaml")

        root = Path(cfg["dataset"]["root"])
        cfg["dataset"]["root"] = str(root if root.is_absolute() else (_REPO / root).resolve())
        train_ds = build_dataset(cfg, split="train")
        val_ds = build_dataset(cfg, split="val")

        bs = int(cfg["dataset"].get("batch_size", 4))
        nw = int(cfg["dataset"].get("num_workers", 4))
        sampler = (
            DistributedSampler(train_ds, num_replicas=world, rank=rank, shuffle=True, seed=seed)
            if ddp
            else None
        )
        loader = DataLoader(
            train_ds,
            batch_size=bs,
            shuffle=sampler is None,
            sampler=sampler,
            num_workers=nw,
            pin_memory=device.type == "cuda",
            drop_last=ddp,
        )
        val_loader = (
            DataLoader(
                val_ds,
                batch_size=bs,
                shuffle=False,
                num_workers=nw,
                pin_memory=device.type == "cuda",
            )
            if is_main
            else None
        )

        epochs = int(train_cfg.get("epochs", 200))
        eval_every = int(train_cfg.get("eval_every_epochs", 5))
        threshold = float(eval_cfg.get("threshold", train_cfg.get("threshold", 0.4)))
        sel_metric = str(eval_cfg.get("selection_metric", "mdice"))
        best_score: Optional[float] = None
        step = 0

        for epoch in range(epochs):
            model.train()
            if sampler is not None:
                sampler.set_epoch(epoch)
            for batch in loader:
                x = batch["image"].to(device, non_blocking=True)
                mask = batch["mask"].to(device, non_blocking=True).float()
                if batch_aug is not None:
                    x, mask = batch_aug(x, mask)
                loss = criterion(model(x), mask)
                opt.zero_grad()
                loss.backward()
                opt.step()
                step += 1
                loss_v = float(loss.detach())
                if csv_log is not None:
                    csv_log.log(epoch=epoch, step=step, loss=loss_v, lr=opt.param_groups[0]["lr"])
                if is_main and step % 20 == 0:
                    print(f"epoch={epoch} step={step} loss={loss_v:.4f}", flush=True)
                if args.max_steps and step >= args.max_steps:
                    break

            do_eval = (eval_every > 0 and (epoch + 1) % eval_every == 0) or (
                epoch == epochs - 1
            ) or bool(args.max_steps and step >= args.max_steps)
            if do_eval and is_main and val_loader is not None:
                metrics = evaluate_loader(
                    unwrap_model(model),
                    val_loader,
                    device=device,
                    threshold=threshold,
                    selection_metric=sel_metric,
                )
                score = float(metrics["val_score"])
                is_best = better_score(score, best_score)
                if is_best:
                    best_score = score
                    save_ckpt(out_dir / "best.pt", model, cfg, opt, epoch, step, metrics)
                print(
                    f"[val] epoch={epoch} mIoU={metrics['val_miou']*100:.2f}% "
                    f"mDice={metrics['val_mdice']*100:.2f}% "
                    f"CrackDice={metrics['val_dice_fg']*100:.2f}%"
                    + (" [BEST]" if is_best else ""),
                    flush=True,
                )
                if csv_log is not None:
                    csv_log.log(
                        epoch=epoch,
                        step=step,
                        loss=float("nan"),
                        lr=opt.param_groups[0]["lr"],
                        val_mdice=metrics["val_mdice"],
                        val_miou=metrics["val_miou"],
                        val_dice_fg=metrics["val_dice_fg"],
                        val_iou_fg=metrics["val_iou_fg"],
                        is_best=int(is_best),
                    )
            if ddp:
                dist.barrier()
            if args.max_steps and step >= args.max_steps:
                break

        if is_main:
            save_ckpt(out_dir / "last.pt", model, cfg, opt, epochs - 1, step)
    finally:
        if csv_log is not None:
            csv_log.close()
        if ddp and dist.is_initialized():
            dist.barrier()
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
