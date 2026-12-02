#!/usr/bin/env python3
"""Run paired RGB + thermal crack segmentation inference with RAIDNet.

Example:
  python scripts/infer.py \
    --ckpt weight/Masonry_RAIDNet.pt \
    --rgb path/to/rgb.png \
    --thermal path/to/thermal.png \
    --out pred_mask.png
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import yaml

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from dataset.dataloader import normalize_rgb, normalize_stable, read_gray3, read_rgb
from model.model import build_raidnet, load_raid_state_dict


def _load_pair(rgb_path: Path, thermal_path: Path, size: int) -> torch.Tensor:
    detail = normalize_rgb(read_rgb(rgb_path, (size, size)))
    stable = normalize_stable(read_gray3(thermal_path, (size, size)))
    paired = np.concatenate([detail, stable], axis=2).transpose(2, 0, 1)
    return torch.from_numpy(paired).unsqueeze(0).float()


@torch.no_grad()
def _predict_prob(model: torch.nn.Module, x: torch.Tensor, tta: bool = False) -> torch.Tensor:
    if not tta:
        return torch.sigmoid(model(x))
    probs = [torch.sigmoid(model(x))]
    probs.append(torch.flip(torch.sigmoid(model(torch.flip(x, dims=[-1]))), dims=[-1]))
    probs.append(torch.flip(torch.sigmoid(model(torch.flip(x, dims=[-2]))), dims=[-2]))
    return sum(probs) / len(probs)


def main() -> int:
    parser = argparse.ArgumentParser(description="RAIDNet RGB-T image pair inference")
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO / "config" / "RAIDNet.yaml",
    )
    parser.add_argument("--ckpt", type=Path, required=True, help="Checkpoint path (.pt)")
    parser.add_argument("--rgb", type=Path, required=True, help="Visible RGB image")
    parser.add_argument("--thermal", type=Path, required=True, help="Thermal IR image")
    parser.add_argument("--out", type=Path, default=Path("pred_mask.png"))
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--tta", action="store_true", help="Enable flip TTA")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        token = str(args.device).strip()
        device = torch.device(f"cuda:{token}" if token.isdigit() else token)

    model = build_raidnet(cfg, device=device)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    load_raid_state_dict(model, state, strict=True)
    del ckpt, state
    model.eval()

    x = _load_pair(args.rgb, args.thermal, args.size).to(device)
    prob = _predict_prob(model, x, tta=args.tta)
    mask = (prob[0, 0].cpu().numpy() >= float(args.threshold)).astype(np.uint8) * 255

    args.out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask).save(args.out)
    print(f"Saved binary crack mask -> {args.out} (shape={tuple(mask.shape)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
