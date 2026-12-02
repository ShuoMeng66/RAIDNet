# RAIDNet: Residual-Aware Inter-modal Detail Network for RGB-T Crack Segmentation

Official PyTorch implementation of **RAIDNet: Residual-Aware Inter-modal Detail Network for RGB-T Crack Segmentation** (*Automation in Construction*).

RAIDNet is a dual-stream RGB-thermal (RGB-T) crack segmentation network designed to suppress cross-modal contamination while preserving thin crack trajectories and weak structural boundaries across visible and thermal infrared modalities.

| Journal | Pretrained Weights | Environment |
|---|---|---|
| *Automation in Construction* | [`weight/`](weight) (Git LFS) & [Release `weights-v1`](https://github.com/ShuoMeng66/RAIDNet/releases/tag/weights-v1) | Python >= 3.10, PyTorch >= 2.0 |

## Architecture Overview

Each core module in the paper corresponds directly to a single source file under [`model/`](model):

| Paper Module | Source File | Description |
|---|---|---|
| **Overall Dual-Stream Trunk & CMF** | [`model/model.py`](model/model.py) | Dual-stream encoder-decoder, Conflict-guided Mask Fusion (CMF) head, `RAIDNet` wrapper, and strict checkpoint loader |
| **DLSC** (Direction-aware Local Sampling Convolution) | [`model/DLSC.py`](model/DLSC.py) | Four-stencil directional basis mixing with learnable 2-D offsets in modality-tailored visible and thermal encoder blocks |
| **SRA** (Selective Residual Allocation) | [`model/SRA.py`](model/SRA.py) | Pixelwise bidirectional routing with explicit contamination suppression and Sinkhorn residual calibration |
| **HDR** (Hierarchical Detail Refinement) | [`model/HDR.py`](model/HDR.py) | Inter-stage decoder calibration (`D3`, `D2`) guided by semantic-gap and rectilinear structural cues |

## Repository Structure

```text
RAIDNet/
├── config/
│   └── RAIDNet.yaml                # Model, training, and evaluation configuration
├── data/
│   ├── crack900.yaml               # Masonry structure dataset specification
│   └── crack448.yaml               # Asphalt pavement dataset specification
├── dataset/
│   └── dataloader.py               # Paired RGB-T crack dataset & dataloader builder
├── model/
│   ├── model.py                    # Overall dual-stream network, CMF head & loader
│   ├── DLSC.py                     # Direction-aware Local Sampling Convolution
│   ├── SRA.py                      # Selective Residual Allocation
│   └── HDR.py                      # Hierarchical Detail Refinement
├── scripts/
│   ├── eval.py                     # Validation split evaluation & complexity profiling
│   ├── infer.py                    # Paired RGB + thermal image inference
│   └── prepare_crack448.py         # Raw Crack448 train/val split formatter
├── utils/
│   ├── augment.py                  # Paired RGB-T geometric & photometric augmentation
│   ├── loss.py                     # Online Hard Mining BCE + global Dice loss
│   └── metrics.py                  # Segmentation metrics & parameter/FLOPs counter
├── weight/
│   ├── Masonry_RAIDNet.pt          # Pretrained Masonry (Crack900) checkpoint (Git LFS)
│   └── Asphalt_RAIDNet.pt          # Pretrained Asphalt (Crack448) checkpoint (Git LFS)
├── requirements.txt
└── train.py                        # Single-GPU and DDP training entry point
```

## Installation

```bash
git clone https://github.com/ShuoMeng66/RAIDNet.git
cd RAIDNet
git lfs pull
pip install -r requirements.txt
```

## Data Preparation

Experiments use two public aligned RGB-T crack segmentation datasets (obtained from their original repositories and not redistributed here):

1. **Masonry Structure RGB-T Crack Dataset (Crack900)** — 731 training and 183 validation pairs: [Mendeley Data (`10.17632/kz84t85z66.1`)](https://data.mendeley.com/datasets/kz84t85z66/1)
2. **Asphalt Pavement RGB-T Crack Dataset (Crack448)** — 358 training and 90 validation pairs: [Zenodo (`10.5281/zenodo.11624965`)](https://doi.org/10.5281/zenodo.11624965)

Organize the datasets under `data/` to match `data/crack900.yaml` and `data/crack448.yaml`:

```text
data/
├── crack900/
│   ├── train/{1_RGB,2_IR,labels}/    # or train/{images,image,labels}/
│   └── val/{1_RGB,2_IR,labels}/
└── crack448/
    ├── train/{images,image,labels}/
    └── val/{images,image,labels}/
```

For Crack448, convert the raw Zenodo folders (`01-Visible images`, `02-Infrared images`, `04-Ground truth`) into the `train/` and `val/` split layout with:

```bash
python scripts/prepare_crack448.py --source /path/to/raw_crack448 --output data/crack448
```

## Quick Start / Inference

RAIDNet accepts a 6-channel tensor `[B, 6, H, W]` formed by concatenating the normalized 3-channel RGB image (`x[:, 0:3]`) and the single-channel thermal image repeated to 3 channels (`x[:, 3:6]`).

```python
import torch
import yaml
from model import build_model, load_raid_state_dict

with open("config/RAIDNet.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

model = build_model(cfg).eval()

ckpt = torch.load("weight/Masonry_RAIDNet.pt", map_location="cpu", weights_only=False)
state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
missing, unexpected = load_raid_state_dict(model, state, strict=True)
assert not missing and not unexpected

with torch.no_grad():
    x = torch.randn(1, 6, 256, 256)
    logits = model(x)                  # (1, 1, 256, 256)
    mask = (torch.sigmoid(logits) >= 0.4).float()
```

Run inference on a paired RGB and thermal image:

```bash
python scripts/infer.py \
  --ckpt weight/Masonry_RAIDNet.pt \
  --rgb path/to/rgb.png \
  --thermal path/to/thermal.png \
  --out pred_mask.png
```

## Training & Evaluation

```bash
# Single-GPU training
python train.py --config config/RAIDNet.yaml --data data/crack900.yaml --device 0

# 4-GPU DistributedDataParallel (DDP) training (paper setting)
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29501 \
  train.py --config config/RAIDNet.yaml --data data/crack900.yaml

# Evaluate pretrained checkpoints on validation splits
python scripts/eval.py --ckpt weight/Masonry_RAIDNet.pt --data data/crack900.yaml --device 0
python scripts/eval.py --ckpt weight/Asphalt_RAIDNet.pt --data data/crack448.yaml --device 0
```

## Pretrained Weights

- **Repository (`weight/` via Git LFS)**:
  - `weight/Masonry_RAIDNet.pt` — RAIDNet checkpoint trained on the masonry structure dataset (Crack900).
  - `weight/Asphalt_RAIDNet.pt` — RAIDNet checkpoint trained on the asphalt pavement dataset (Crack448).
- **GitHub Release [`weights-v1`](https://github.com/ShuoMeng66/RAIDNet/releases/tag/weights-v1) (31 assets)**:
  - `Masonry_RAIDNet.pt` and `Asphalt_RAIDNet.pt`, together with 29 reproduced single-modality and RGB-T comparison baselines named `<Dataset>_<Model>[_<Modality>].pth` (where `<Dataset>` is `Masonry` or `Asphalt` and `<Modality>` is `RGB`, `IR`, or `RGBT`).

## Quantitative Results

All metrics are evaluated at `512x512` input resolution with probability threshold `0.4`. `↑` indicates higher is better; `↓` indicates lower is better.

### Masonry Structure Dataset (Crack900)

| Modality | Method | Params (M) ↓ | GFLOPs ↓ | Precision (%) ↑ | Recall (%) ↑ | Specificity (%) ↑ | mIoU (%) ↑ | Crack Dice (%) ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RGB | SegFormer-B2 | 24.72 | **35.76** | 62.57 | 58.81 | 99.82 | 71.55 | 60.63 |
| Thermal | DeepLabV3+ | 43.58 | 352.03 | 75.26 | 60.47 | 99.90 | 75.07 | 67.06 |
| Thermal | SegFormer-B2 | 24.72 | **35.76** | 74.16 | 63.09 | 99.89 | 75.71 | 68.17 |
| RGB-T | HRNet-W18 | **9.64** | 36.93 | 70.31 | 50.18 | 99.89 | 70.52 | 58.56 |
| RGB-T | DeepLabV3+ | 43.58 | 352.14 | 71.94 | 53.54 | 99.89 | 71.97 | 61.39 |
| RGB-T | U-Net | 29.06 | 405.61 | 74.38 | 60.83 | 99.89 | 74.99 | 66.93 |
| RGB-T | SegFormer-B2 | 24.73 | 36.07 | 73.89 | 61.67 | 99.89 | 75.16 | 67.23 |
| RGB-T | SPMFNet | — | — | 66.63 | 64.89 | 99.83 | 74.31 | 65.75 |
| RGB-T | **RAIDNet (Ours)** | 26.03 | 405.46 | 72.09 | **67.15** | 99.87 | **76.50** | **69.53** |

### Asphalt Pavement Dataset (Crack448)

| Modality | Method | Params (M) ↓ | GFLOPs ↓ | Dice (%) ↑ | IoU (%) ↑ | Precision (%) ↑ | Recall (%) ↑ | Specificity (%) ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| RGB | HRNet-W18 | **9.64** | 36.70 | 85.87 | 75.24 | 88.09 | 83.76 | 99.18 |
| RGB | SegFormer-B2 | 24.72 | **35.76** | 86.83 | 76.73 | 88.98 | 84.78 | 99.24 |
| Thermal | SegFormer-B2 | 24.72 | **35.76** | 72.94 | 57.41 | 68.67 | 77.79 | 97.42 |
| RGB-T | DeepLabV3 | 68.10 | 539.12 | 81.10 | 68.21 | 81.63 | 80.58 | 98.68 |
| RGB-T | HRNet-W18 | **9.64** | 36.93 | 81.96 | 69.43 | 84.86 | 79.25 | 98.97 |
| RGB-T | U-Net | 29.06 | 405.61 | 83.42 | 71.56 | 85.85 | 81.13 | 99.03 |
| RGB-T | SegFormer-B2 | 24.73 | 36.07 | 84.01 | 72.42 | 83.57 | 84.45 | 98.79 |
| RGB-T | **RAIDNet (Ours)** | 26.03 | 405.46 | **88.74** | **79.76** | **89.28** | **88.21** | **99.43** |

## Citation

```bibtex
@article{chen2026raidnet,
  title   = {RAIDNet: Residual-Aware Inter-modal Detail Network for RGB-T Crack Segmentation},
  author  = {Chen, Rongjie and Ai, Yandi},
  journal = {Automation in Construction},
  year    = {2026}
}
```

## License

This repository is released for academic research use.
