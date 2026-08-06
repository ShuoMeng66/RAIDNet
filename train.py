"""Train RAID-Net (single-GPU).

Examples:
  python train.py --config config/A1-hireg-curriculum.yaml --data data/config/crack900.yaml --smoke
  python train.py --config config/A1-hireg-curriculum.yaml --data data/config/crack900.yaml
"""

from __future__ import annotations

import argparse
import copy
import csv
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

_REPO = Path(__file__).resolve().parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from dataset.dataloader import build_dataset
from model.model import build_raidnet
from utils.augment import BatchAugmentor
from utils.eval_loop import better_score, evaluate_loader
from utils.noise import IndustrialNoiseSimulator
from utils.ohm import OHMLoss, ohm_from_dict
from utils.tta import tta_from_dict

_CSV_FIELDS = (
    "epoch",
    "step",
    "loss",
    "lr",
    "time_sec",
    "val_score",
    "val_f1",
    "val_iou",
    "val_miou",
    "is_best",
)


class CsvLogger:
    """Append-only training log → ``train_log.csv`` under the run output dir."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._t0 = time.perf_counter()
        write_header = not self.path.is_file() or self.path.stat().st_size == 0
        self._fp = self.path.open("a", newline="", encoding="utf-8")
        self._writer = csv.DictWriter(self._fp, fieldnames=_CSV_FIELDS, extrasaction="ignore")
        if write_header:
            self._writer.writeheader()
            self._fp.flush()

    def log(self, *, epoch: int, step: int, loss: float, lr: float, **extra) -> None:
        row = {
            "epoch": int(epoch),
            "step": int(step),
            "loss": f"{float(loss):.6f}",
            "lr": f"{float(lr):.8e}",
            "time_sec": f"{time.perf_counter() - self._t0:.3f}",
            "val_score": "",
            "val_f1": "",
            "val_iou": "",
            "val_miou": "",
            "is_best": "",
        }
        for k, v in extra.items():
            if k in row and v is not None and v != "":
                row[k] = v if isinstance(v, str) else (f"{float(v):.6f}" if isinstance(v, float) else v)
        self._writer.writerow(row)
        self._fp.flush()

    def close(self) -> None:
        self._fp.close()


def resolve_output_dir(train_cfg: dict, default: str = "experiments/raidnet") -> Path:
    out = Path(train_cfg.get("output_dir", default))
    if not out.is_absolute():
        out = (_REPO / out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    return out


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


def _resolve_path(p: Path) -> Path:
    if p.is_absolute():
        return p
    return (_REPO / p).resolve()


def normalize_data_cfg(raw: dict) -> dict:
    if not raw:
        return {}
    if "dataset" in raw and isinstance(raw["dataset"], dict) and "path" not in raw and "root" not in raw:
        ds = dict(raw["dataset"])
        if "path" in ds and "root" not in ds:
            ds["root"] = ds["path"]
        return {**{k: v for k, v in raw.items() if k != "dataset"}, "dataset": ds}

    if "path" in raw or ("nc" in raw and "root" not in (raw.get("dataset") or {})):
        path = raw.get("path") or (raw.get("dataset") or {}).get("root")
        name = raw.get("name") or Path(str(path or "dataset")).name
        task = str(raw.get("task", "binary")).lower()
        nc = int(raw.get("nc", 1 if task == "binary" else 1))
        names = raw.get("names") or (["crack"] if nc == 1 else [str(i) for i in range(nc)])
        ds = {
            "name": name,
            "root": path,
            "split_train": raw.get("train", "train"),
            "split_val": raw.get("val", raw.get("test", "val")),
            "image_size": int(raw.get("imgsz", raw.get("image_size", 512))),
            "batch_size": int(raw.get("batch", raw.get("batch_size", 4))),
            "num_workers": int(raw.get("workers", raw.get("num_workers", 0))),
            "num_classes": nc,
            "names": names,
            "task": task,
        }
        if isinstance(raw.get("dataset"), dict):
            ds = deep_merge(ds, raw["dataset"])
            if "path" in ds and "root" not in ds:
                ds["root"] = ds.pop("path")
        out = {
            k: v
            for k, v in raw.items()
            if k
            not in {
                "path",
                "train",
                "val",
                "test",
                "nc",
                "names",
                "imgsz",
                "batch",
                "workers",
                "task",
                "name",
                "dataset",
                "image_size",
                "batch_size",
                "num_workers",
                "num_classes",
            }
        }
        out["dataset"] = ds
        return out

    if "dataset" in raw:
        ds = dict(raw["dataset"])
        if "path" in ds and "root" not in ds:
            ds["root"] = ds["path"]
        return {**raw, "dataset": ds}
    return raw


def merge_configs(ablation: dict, data: dict | None) -> dict:
    data_n = normalize_data_cfg(data or {})
    cfg = deep_merge(data_n, ablation or {})
    ds = cfg.setdefault("dataset", {})
    raid = cfg.setdefault("raid", {})
    tie = cfg.setdefault("tie", {})  # legacy alias of raid
    # Keep raid/tie num_classes in sync with dataset
    for blk in (raid, tie):
        if "num_classes" in ds and "num_classes" not in blk:
            blk["num_classes"] = ds["num_classes"]
        elif "num_classes" in blk and "num_classes" not in ds:
            ds["num_classes"] = blk["num_classes"]
    for k, v in list(raid.items()):
        tie.setdefault(k, v)
    for k, v in list(tie.items()):
        raid.setdefault(k, v)
    train = cfg.setdefault("train", {})
    train["ddp"] = False
    return cfg


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_ckpt(path: Path, model, cfg, opt, epoch: int, step: int, metrics: Optional[dict] = None) -> None:
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "cfg": cfg,
            "epoch": epoch,
            "step": step,
            "metrics": metrics or {},
        },
        path,
    )


def main():
    p = argparse.ArgumentParser(description="Train RAID-Net")
    p.add_argument("--config", type=Path, required=True, help="Method yaml under config/")
    p.add_argument("--data", type=Path, default=None, help="Dataset yaml under data/config/")
    p.add_argument("--smoke", action="store_true", help="Synthetic smoke train")
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--epochs", type=int, default=None, help="Override train.epochs in yaml")
    p.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device id or name: 0 / cuda:0 / cpu (default: cuda:0 if available else cpu)",
    )
    args = p.parse_args()

    ablation = load_cfg(args.config)
    data_cfg = load_cfg(args.data) if args.data else {}
    cfg = merge_configs(ablation, data_cfg)

    if args.epochs is not None:
        cfg.setdefault("train", {})["epochs"] = int(args.epochs)

    seed = int(cfg.get("train", {}).get("seed", 42))
    set_seed(seed)

    if args.device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    else:
        d = str(args.device).strip()
        if d.isdigit():
            device = torch.device(f"cuda:{d}")
        else:
            device = torch.device(d)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise SystemExit(f"CUDA requested ({device}) but torch.cuda.is_available() is False")
        torch.cuda.set_device(device)
    print(f"[train] device={device}" + (f" ({torch.cuda.get_device_name(device)})" if device.type == "cuda" else ""))

    if "dataset" in cfg and "num_classes" in cfg["dataset"]:
        nc = int(cfg["dataset"]["num_classes"])
        cfg.setdefault("raid", {})["num_classes"] = nc
        cfg.setdefault("tie", {})["num_classes"] = nc

    model = build_raidnet(cfg, device=device)
    model.train()
    train_cfg = cfg.get("train", {})
    eval_cfg = cfg.get("eval", {})
    opt = torch.optim.Adam(
        model.parameters(),
        lr=float(train_cfg.get("lr", 1e-4)),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    sim = IndustrialNoiseSimulator()
    curriculum = bool(train_cfg.get("industrial_curriculum", True))
    p_cur = float(train_cfg.get("curriculum_prob", 0.5))
    num_classes = int(
        (cfg.get("raid") or cfg.get("tie") or {}).get("num_classes", 1) or 1
    )
    ignore_index = int(train_cfg.get("ignore_index", 255))
    log_every = int(train_cfg.get("log_every", 1))
    print_every = int(train_cfg.get("print_every", 20))
    # Periodic val: NOT every epoch (slow). Default every 5 epochs; also last epoch.
    eval_every_epochs = int(train_cfg.get("eval_every_epochs", eval_cfg.get("every_epochs", 5)))
    eval_max_batches = int(train_cfg.get("eval_max_batches", eval_cfg.get("max_batches", 0)))
    val_threshold = float(eval_cfg.get("threshold", train_cfg.get("threshold", 0.40)))
    # Keep eval.tta in cfg for inference scripts (not used in train val — too slow)
    _ = tta_from_dict(eval_cfg.get("tta", {"enable": False}))

    aug_cfg = train_cfg.get("augment", True)
    if aug_cfg is False:
        batch_aug = None
    elif isinstance(aug_cfg, dict):
        batch_aug = BatchAugmentor(aug_cfg, p=float(aug_cfg.get("p", 1.0)))
    else:
        batch_aug = BatchAugmentor({})

    ohm_cfg = ohm_from_dict(train_cfg.get("ohm", {"enable": True, "keep_ratio": 0.25}))
    criterion = OHMLoss(ohm_cfg, num_classes=num_classes, ignore_index=ignore_index)
    if ohm_cfg.enable:
        print(f"[train] OHM on keep_ratio={ohm_cfg.keep_ratio} min_kept={ohm_cfg.min_kept}")
    else:
        print("[train] OHM off (full-pixel loss)")
    print(
        f"[train] epochs={int(train_cfg.get('epochs', 1))} "
        f"eval_every_epochs={eval_every_epochs} eval_max_batches={eval_max_batches or 'all'}"
    )

    out = resolve_output_dir(
        train_cfg,
        default="experiments/smoke" if args.smoke else "experiments/raidnet",
    )
    csv_path = out / str(train_cfg.get("csv_name", "train_log.csv"))
    csv_log: Optional[CsvLogger] = CsvLogger(csv_path)
    print(f"[train] csv → {csv_path}")

    def current_lr() -> float:
        return float(opt.param_groups[0]["lr"])

    best_score: Optional[float] = None

    try:
        if args.smoke:
            steps = max(args.max_steps, 3)
            for step in range(1, steps + 1):
                x = torch.randn(2, 6, 128, 128, device=device)
                if num_classes <= 1:
                    y = (torch.rand(2, 1, 128, 128, device=device) > 0.85).float()
                else:
                    y = torch.randint(0, num_classes, (2, 128, 128), device=device)
                if batch_aug is not None:
                    x, y = batch_aug(x, y)
                if curriculum:
                    x = sim.random_train_aug(x, p=p_cur)
                logits = model(x)
                if isinstance(logits, (tuple, list)):
                    logits = logits[0]
                if num_classes <= 1:
                    if y.ndim == 3:
                        y = y.unsqueeze(1)
                    y = y.float()
                else:
                    if y.ndim == 4:
                        y = y.squeeze(1)
                loss = criterion(logits, y)
                opt.zero_grad()
                loss.backward()
                opt.step()
                loss_v = float(loss.detach())
                if log_every <= 1 or step % log_every == 0:
                    csv_log.log(epoch=0, step=step, loss=loss_v, lr=current_lr())
                print(f"[smoke] step={step} loss={loss_v:.4f}")
            save_ckpt(out / "smoke.pt", model, cfg, opt, 0, steps)
            print(f"[smoke] saved {out / 'smoke.pt'}")
            return

        if "dataset" not in cfg or "root" not in cfg["dataset"]:
            raise SystemExit("Missing dataset.root — pass --data data/config/<name>.yaml")

        cfg["dataset"]["root"] = str(_resolve_path(Path(cfg["dataset"]["root"])))
        train_ds = build_dataset(cfg, split="train")
        try:
            val_ds = build_dataset(cfg, split="val")
        except Exception as exc:
            print(f"[train] WARN val set unavailable ({exc}); training without eval/best")
            val_ds = None

        nw = int(cfg["dataset"].get("num_workers", 0))
        bs = int(cfg["dataset"].get("batch_size", 4))
        loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=nw, pin_memory=device.type == "cuda")
        val_loader = None
        if val_ds is not None:
            val_loader = DataLoader(
                val_ds,
                batch_size=bs,
                shuffle=False,
                num_workers=nw,
                pin_memory=device.type == "cuda",
            )

        epochs = int(train_cfg.get("epochs", 1))
        max_steps = args.max_steps
        step = 0

        def maybe_eval(epoch: int, force: bool = False) -> Optional[dict]:
            nonlocal best_score
            if val_loader is None:
                return None
            # Skip most epochs; always allow force (e.g. final / max_steps)
            do = force or (eval_every_epochs > 0 and (epoch + 1) % eval_every_epochs == 0)
            if not do:
                return None
            metrics = evaluate_loader(
                model,
                val_loader,
                device,
                num_classes=num_classes,
                threshold=val_threshold,
                ignore_index=ignore_index,
                max_batches=eval_max_batches,
            )
            score = float(metrics["val_score"])
            is_best = better_score(score, best_score, higher_is_better=True)
            if is_best:
                best_score = score
                save_ckpt(out / "best.pt", model, cfg, opt, epoch, step, metrics)
                print(f"[val] NEW BEST score={score:.4f} → {out / 'best.pt'}")
            # compact log line
            keys = ("val_f1", "val_iou", "val_miou", "val_score")
            parts = [f"{k}={metrics[k]:.4f}" for k in keys if k in metrics]
            print(f"[val] epoch={epoch} step={step} " + " ".join(parts))
            csv_log.log(
                epoch=epoch,
                step=step,
                loss=float("nan"),
                lr=current_lr(),
                val_score=score,
                val_f1=metrics.get("val_f1"),
                val_iou=metrics.get("val_iou"),
                val_miou=metrics.get("val_miou"),
                is_best=int(is_best),
            )
            return metrics

        for epoch in range(epochs):
            model.train()
            for batch in loader:
                x = batch["image"].to(device, non_blocking=True)
                mask = batch["mask"].to(device, non_blocking=True)
                if batch_aug is not None:
                    x, mask = batch_aug(x, mask)
                if curriculum:
                    x = sim.random_train_aug(x, p=p_cur)
                logits = model(x)
                if isinstance(logits, (tuple, list)):
                    logits = logits[0]
                if num_classes <= 1:
                    if mask.ndim == 3:
                        mask = mask.unsqueeze(1).float()
                    else:
                        mask = mask.float()
                    if mask.max() > 1.5:
                        mask = (mask > 0).float()
                else:
                    if mask.ndim == 4:
                        mask = mask.squeeze(1)
                loss = criterion(logits, mask)
                opt.zero_grad()
                loss.backward()
                opt.step()
                step += 1
                loss_v = float(loss.detach())
                if log_every <= 1 or step % log_every == 0:
                    csv_log.log(epoch=epoch, step=step, loss=loss_v, lr=current_lr())
                if print_every > 0 and step % print_every == 0:
                    print(f"epoch={epoch} step={step} loss={loss_v:.4f}")
                if max_steps and step >= max_steps:
                    print("[train] hit max_steps")
                    maybe_eval(epoch, force=True)
                    save_ckpt(out / "last.pt", model, cfg, opt, epoch, step)
                    print(f"[train] saved {out / 'last.pt'}")
                    if best_score is not None:
                        print(f"[train] best_score={best_score:.4f}")
                    return

            # End of epoch: periodic val only
            maybe_eval(epoch, force=(epoch == epochs - 1))

        save_ckpt(out / "last.pt", model, cfg, opt, epochs - 1, step)
        print(f"[train] saved {out / 'last.pt'}")
        if best_score is not None:
            print(f"[train] best_score={best_score:.4f} @ {out / 'best.pt'}")
        print(f"[train] csv saved {csv_path}")
    finally:
        if csv_log is not None:
            csv_log.close()


if __name__ == "__main__":
    main()
