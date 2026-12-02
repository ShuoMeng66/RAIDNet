"""Segmentation metrics and model complexity helpers for RAIDNet."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


def _nanmean(values: Sequence[float]) -> float:
    valid = [float(v) for v in values if v == v]
    return float(sum(valid) / len(valid)) if valid else float("nan")


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    threshold: float = 0.40,
    max_batches: int = 0,
    selection_metric: str = "mdice",
) -> Dict[str, float]:
    """Evaluate binary crack segmentation metrics accumulated on-device."""
    was_training = model.training
    model.eval()
    thr = float(threshold)
    eps = 1e-6

    inter = torch.zeros(2, device=device, dtype=torch.float64)
    pred_area = torch.zeros(2, device=device, dtype=torch.float64)
    label_area = torch.zeros(2, device=device, dtype=torch.float64)

    n_batches = 0
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True).float()
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if mask.max() > 1.5:
            mask = (mask > 0).float()

        logits = model(x)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        pred = (torch.sigmoid(logits) >= thr).to(dtype=torch.long).view(-1)
        tgt = (mask >= 0.5).to(dtype=torch.long).view(-1)
        for c in (0, 1):
            pc = pred == c
            tc = tgt == c
            inter[c] += (pc & tc).sum().to(dtype=torch.float64)
            pred_area[c] += pc.sum().to(dtype=torch.float64)
            label_area[c] += tc.sum().to(dtype=torch.float64)

        n_batches += 1
        if max_batches > 0 and n_batches >= max_batches:
            break

    if was_training:
        model.train()

    union = pred_area + label_area - inter
    iou = (inter / (union + eps)).tolist()
    dice = (2.0 * inter / (pred_area + label_area + eps)).tolist()
    recall = (inter / (label_area + eps)).tolist()
    precision = (inter / (pred_area + eps)).tolist()
    fscore = [
        float(2.0 * p * r / (p + r + eps)) if (p + r) > 0 else 0.0
        for p, r in zip(precision, recall)
    ]

    out: Dict[str, float] = {
        "val_aacc": float(inter.sum() / (label_area.sum() + eps)),
        "val_miou": _nanmean(iou),
        "val_mdice": _nanmean(dice),
        "val_mfscore": _nanmean(fscore),
        "val_iou_bg": float(iou[0]),
        "val_iou_fg": float(iou[1]),
        "val_dice_bg": float(dice[0]),
        "val_dice_fg": float(dice[1]),
        "val_precision_fg": float(precision[1]),
        "val_recall_fg": float(recall[1]),
        "val_recall_bg": float(recall[0]),
        "val_f1": float(fscore[1]),
        "val_iou": float(iou[1]),
        "val_batches": float(n_batches),
    }

    aliases = {
        "mdice": "val_mdice",
        "miou": "val_miou",
        "f1": "val_f1",
        "iou": "val_iou",
    }
    sel_key = aliases.get(selection_metric.strip().lower(), "val_mdice")
    out["val_score"] = float(out.get(sel_key, out["val_mdice"]))
    out["val_selection"] = sel_key
    return out


def better_score(
    new: float, best: Optional[float], higher_is_better: bool = True
) -> bool:
    if best is None:
        return True
    return new > best if higher_is_better else new < best


@torch.no_grad()
def count_params_and_gflops(
    model: nn.Module, input_size: int = 512, device: Optional[torch.device] = None
) -> Dict[str, float]:
    """Compute parameter count (M) and FLOPs (GFLOPs) at ``(1, 6, H, W)``."""
    dev = device or next(model.parameters()).device
    params = sum(int(p.numel()) for p in model.parameters())
    example = torch.randn(1, 6, int(input_size), int(input_size), device=dev)

    was_training = model.training
    model.eval()
    flops = 0.0
    try:
        from torch.profiler import ProfilerActivity, profile

        acts = [ProfilerActivity.CPU] + (
            [ProfilerActivity.CUDA] if example.is_cuda else []
        )
        with profile(activities=acts, with_flops=True, record_shapes=False) as prof:
            _ = model(example)
        flops = sum(float(getattr(e, "flops", 0) or 0) for e in prof.key_averages())
    except Exception:
        flops = 0.0
    if was_training:
        model.train()

    return {
        "params": float(params),
        "params_M": round(params / 1.0e6, 2),
        "gflops": round(flops / 1.0e9, 2) if flops > 0 else float("nan"),
    }


__all__ = ["evaluate_loader", "better_score", "count_params_and_gflops"]
