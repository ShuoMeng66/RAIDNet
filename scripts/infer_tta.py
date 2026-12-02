#!/usr/bin/env python3
"""Run single-pair or test-time-augmented (TTA) inference with RAIDNet.

Examples:
  # Paired RGB + thermal image inference:
  python scripts/infer_tta.py --config config/main/A4_full.yaml \
    --ckpt Masonry/RAIDNet_best.pt --rgb sample_rgb.png --thermal sample_ir.png --out pred_mask.png

  # Synthetic tensor sanity check:
  python scripts/infer_tta.py --config config/main/A4_full.yaml --ckpt Masonry/RAIDNet_best.pt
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

from dataset._crack import normalize_rgb, normalize_stable, read_gray3, read_rgb
from model.model import build_raidnet, load_raid_state_dict
from utils.tta import predict_tta, tta_from_dict


def _load_pair_tensor(rgb_path: Path, thermal_path: Path, size: int) -> torch.Tensor:
    detail = normalize_rgb(read_rgb(rgb_path, (size, size)))
    stable = normalize_stable(read_gray3(thermal_path, (size, size)))
    paired = np.concatenate([detail, stable], axis=2).transpose(2, 0, 1)
    return torch.from_numpy(paired).unsqueeze(0).float()


def main() -> int:
    parser = argparse.ArgumentParser(description="RAIDNet inference (with optional TTA)")
    parser.add_argument(
        "--config",
        type=Path,
        default=_REPO / "config" / "main" / "A4_full.yaml",
    )
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--rgb", type=Path, default=None, help="Input visible image")
    parser.add_argument(
        "--thermal", type=Path, default=None, help="Input thermal infrared image"
    )
    parser.add_argument(
        "--out", type=Path, default=None, help="Output binary crack mask PNG"
    )
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--threshold", type=float, default=0.4)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8")) or {}
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        token = str(args.device).strip()
        device = torch.device(f"cuda:{token}" if token.isdigit() else token)

    model = build_raidnet(cfg, device=device)
    if args.ckpt is not None:
        ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        load_raid_state_dict(model, state, strict=True)
        del ckpt, state
    model.eval()

    tta_cfg = tta_from_dict(
        cfg.get("eval", {}).get("tta", {"enable": True, "hflip": True})
    )
    if args.rgb is not None and args.thermal is not None:
        x = _load_pair_tensor(args.rgb, args.thermal, args.size).to(device)
    else:
        x = torch.randn(1, 6, args.size, args.size, device=device)

    with torch.no_grad():
        prob = predict_tta(model, x, tta_cfg)

    if args.out is not None:
        mask = (prob[0, 0].detach().cpu().numpy() >= float(args.threshold)).astype(
            np.uint8
        ) * 255
        args.out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(args.out)
        print(f"Saved binary prediction mask -> {args.out}")

    print(
        f"Prediction shape={tuple(prob.shape)} mean_prob={float(prob.mean()):.4f} tta={tta_cfg}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
