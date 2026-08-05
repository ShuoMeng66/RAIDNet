"""Periodic validation helpers (GPU-side metrics, no per-image CPU roundtrips)."""

from __future__ import annotations

from typing import Dict, Optional

import torch
from torch.utils.data import DataLoader


@torch.no_grad()
def _prepare_mask(mask: torch.Tensor, num_classes: int) -> torch.Tensor:
    if num_classes <= 1:
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        mask = mask.float()
        if mask.max() > 1.5:
            mask = (mask > 0).float()
        return mask
    if mask.ndim == 4:
        mask = mask.squeeze(1)
    return mask.long()


@torch.no_grad()
def evaluate_loader(
    model: torch.nn.Module,
    loader: DataLoader,
    device: torch.device,
    num_classes: int = 1,
    threshold: float = 0.40,
    ignore_index: int = 255,
    max_batches: int = 0,
) -> Dict[str, float]:
    """Run val on ``loader``. Metrics accumulated on device; returns Python floats.

    Parameters
    ----------
    max_batches : int
        If >0, only evaluate this many batches (speed knob).
    """
    model.eval()
    thr = float(threshold)
    eps = 1e-6

    # IMPORTANT: each counter must be its own tensor (never a=b=c=zeros(...)).
    if num_classes <= 1:
        tp = torch.zeros((), device=device, dtype=torch.float64)
        fp = torch.zeros((), device=device, dtype=torch.float64)
        fn = torch.zeros((), device=device, dtype=torch.float64)
        tn = torch.zeros((), device=device, dtype=torch.float64)
    else:
        inter = torch.zeros(num_classes, device=device, dtype=torch.float64)
        union = torch.zeros(num_classes, device=device, dtype=torch.float64)
        correct = torch.zeros((), device=device, dtype=torch.float64)
        total = torch.zeros((), device=device, dtype=torch.float64)

    n_batches = 0
    for batch in loader:
        x = batch["image"].to(device, non_blocking=True)
        mask = _prepare_mask(batch["mask"].to(device, non_blocking=True), num_classes)
        logits = model(x)
        if isinstance(logits, (tuple, list)):
            logits = logits[0]

        if num_classes <= 1:
            prob = torch.sigmoid(logits)
            pred = (prob >= thr).to(dtype=torch.float64)
            tgt = (mask >= 0.5).to(dtype=torch.float64)
            tp += (pred * tgt).sum()
            fp += (pred * (1.0 - tgt)).sum()
            fn += ((1.0 - pred) * tgt).sum()
            tn += ((1.0 - pred) * (1.0 - tgt)).sum()
        else:
            pred = logits.argmax(dim=1)
            valid = mask != ignore_index
            if valid.any():
                correct += (pred[valid] == mask[valid]).sum().to(dtype=torch.float64)
                total += valid.sum().to(dtype=torch.float64)
                for c in range(num_classes):
                    pc = (pred == c) & valid
                    tc = (mask == c) & valid
                    inter[c] += (pc & tc).sum().to(dtype=torch.float64)
                    union[c] += (pc | tc).sum().to(dtype=torch.float64)

        n_batches += 1
        if max_batches > 0 and n_batches >= max_batches:
            break

    model.train()
    if num_classes <= 1:
        precision = float(tp / (tp + fp + eps))
        recall = float(tp / (tp + fn + eps))
        f1 = float(2 * precision * recall / (precision + recall + eps))
        iou = float(tp / (tp + fp + fn + eps))
        mr = float(fn / (tp + fn + eps))
        far = float(fp / (fp + tn + eps))
        return {
            "val_f1": f1,
            "val_iou": iou,
            "val_precision": precision,
            "val_recall": recall,
            "val_miss_rate": mr,
            "val_far": far,
            "val_batches": float(n_batches),
            "val_score": f1,  # selection metric
        }

    ious = []
    for c in range(num_classes):
        u = float(union[c].item())
        ious.append(float(inter[c].item()) / (u + eps) if u > 0 else float("nan"))
    valid_ious = [v for v in ious if v == v]  # drop nan
    miou = float(sum(valid_ious) / max(len(valid_ious), 1))
    acc = float(correct / (total + eps))
    return {
        "val_miou": miou,
        "val_acc": acc,
        "val_batches": float(n_batches),
        "val_score": miou,
    }


def better_score(new: float, best: Optional[float], higher_is_better: bool = True) -> bool:
    if best is None:
        return True
    if higher_is_better:
        return new > best
    return new < best


__all__ = ["evaluate_loader", "better_score"]
