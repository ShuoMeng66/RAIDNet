# RAIDNet: Residual-Aware Inter-modal Detail Network for RGB-T Crack Segmentation

Official PyTorch implementation of **RAIDNet: Residual-Aware Inter-modal Detail Network for RGB-T Crack Segmentation** (*Automation in Construction*).

RAIDNet is a dual-stream RGB-thermal (RGB-T) crack segmentation network designed to suppress cross-modal contamination while preserving thin crack trajectories and weak structural boundaries across visible and thermal infrared modalities.

| Journal | Pretrained Weights | Environment |
|---|---|---|
| *Automation in Construction* | [GitHub Release `weights-v1`](https://github.com/ShuoMeng66/RAIDNet/releases/tag/weights-v1) & Git LFS | Python >= 3.10, PyTorch >= 2.0 |

## Method Highlights

- **Direction-aware Local Sampling Convolution (DLSC)** (`model/modules/fitconv.py`, `model/backbone/dis/dis.py`): Adapts sampling positions to local crack evidence before cross-modal interaction by combining an input-conditioned mixture of four canonical directional stencils with learnable 2-D per-point offsets in modality-tailored visible and thermal encoder blocks.
- **Selective Residual Allocation (SRA)** (`model/backbone/dis/dis.py` — `AERBlock`, `ResidualCalibrationGate`): Regulates cross-modal interaction at decoder stages `D4`, `D3`, and `D2` via pixelwise routing over detail-to-stable transfer, stable-to-detail transfer, and explicit contamination suppression, stabilized by Sinkhorn-projected doubly-stochastic residual calibration gates.
- **Hierarchical Detail Refinement (HDR)** (`model/backbone/dis/dis.py` — `CrackLayerRefineBlock`): Recovers weak crack continuity and sharpens boundaries between consecutive interaction stages (`D3` and `D2`) using semantic-gap and rectilinear structural cues with decoupled spatial-channel gating.
- **Conflict-guided Mask Fusion (CMF)** (`model/backbone/dis/dis.py` — `ConflictGuidedFusionHead`): Integrates the two decoded streams using local Jensen-Shannon divergence, Hellinger distance, and morphological boundary discrepancy cues.

## Installation

```bash
git clone https://github.com/ShuoMeng66/RAIDNet.git
cd RAIDNet
pip install -r requirements.txt
```

Core dependencies: `torch>=2.0`, `numpy`, `Pillow`, `PyYAML`, `tqdm`, `scipy`. To pull the repository-hosted checkpoints directly via Git LFS, ensure `git-lfs` is installed (`git lfs pull`).

## Data Preparation

Experiments use two public aligned RGB-T crack segmentation benchmarks (datasets are obtained from their original repositories and are not redistributed here):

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

To convert the raw Crack448 release (`01-Visible images`, `02-Infrared images`, `04-Ground truth`) into the repository split format and verify both dataset layouts:

```bash
python scripts/prepare_crack448_repo_format.py \
  --source /path/to/raw_crack448 \
  --output data/crack448

python scripts/verify_data_layout.py
```

## Quick Start / Inference

RAIDNet takes a single 6-channel tensor `[B, 6, H, W]` formed by concatenating the normalized 3-channel RGB image (`x[:, 0:3]`) and the single-channel thermal image repeated to 3 channels (`x[:, 3:6]`).

```python
import torch
import yaml
from model.model import build_model, load_raid_state_dict

with open("config/main/A4_full.yaml", encoding="utf-8") as f:
    cfg = yaml.safe_load(f)

model = build_model(cfg["backbone"]).eval()

ckpt = torch.load("Masonry/RAIDNet_best.pt", map_location="cpu", weights_only=False)
state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
missing, unexpected = load_raid_state_dict(model, state, strict=True)
assert not missing and not unexpected

with torch.no_grad():
    x = torch.randn(1, 6, 256, 256)
    logits = model(x)                  # (1, 1, 256, 256)
    mask = (torch.sigmoid(logits) >= 0.4).float()
```

To run inference on a paired RGB and thermal image (with optional test-time augmentation):

```bash
python scripts/infer_tta.py \
  --config config/main/A4_full.yaml \
  --ckpt Masonry/RAIDNet_best.pt \
  --rgb path/to/rgb.png \
  --thermal path/to/thermal.png \
  --out pred_mask.png
```

## Training & Evaluation

```bash
# Structural and checkpoint-layout self-check (no dataset required)
python scripts/selfcheck.py

# Synthetic smoke training check (no dataset required)
python train.py --config config/main/A4_full.yaml --smoke

# Single-GPU training
python train.py --config config/main/A4_full.yaml --data data/crack900.yaml --device 0

# 4-GPU DistributedDataParallel (DDP) training (paper setting)
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 --master_port=29501 \
  train.py --config config/main/A4_full.yaml --data data/crack900.yaml

# Evaluate pretrained checkpoints on validation splits
python scripts/eval.py --ckpt Masonry/RAIDNet_best.pt --data data/crack900.yaml --device 0
python scripts/eval.py --ckpt Asphalt/RAIDNet_best.pt --data data/crack448.yaml --device 0

# Measure parameter count, GFLOPs (at 512x512), and latency
python scripts/measure_efficiency.py --configs config/main/A4_full.yaml --input-size 512 --device 0
```

## Pretrained Weights

Pretrained checkpoints are provided through two channels:

1. **Git LFS (in-repository RAIDNet checkpoints)**:
   - `Masonry/RAIDNet_best.pt` — RAIDNet trained on the masonry structure dataset (Crack900).
   - `Asphalt/RAIDNet_best.pt` — RAIDNet trained on the asphalt pavement dataset (Crack448).
2. **GitHub Release [`weights-v1`](https://github.com/ShuoMeng66/RAIDNet/releases/tag/weights-v1) (31 checkpoint assets)**:
   - RAIDNet checkpoints: `Masonry_RAIDNet.pt`, `Asphalt_RAIDNet.pt`.
   - Reproduced comparison baselines (29 checkpoints) following the naming convention `<Dataset>_<Model>[_<Modality>].pth` (for example, `Masonry_SegFormerB2_RGBT.pth`, `Masonry_SegFormerB2_IR.pth`, `Asphalt_DeepLabV3_RGB.pth`), where `<Dataset>` is `Masonry` or `Asphalt` and `<Modality>` is `RGB`, `IR`, or `RGBT`.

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

## Repository Structure

```text
RAIDNet/
├── Asphalt/RAIDNet_best.pt            # Pretrained Asphalt (Crack448) checkpoint (Git LFS)
├── Masonry/RAIDNet_best.pt            # Pretrained Masonry (Crack900) checkpoint (Git LFS)
├── config/
│   ├── README.md                      # Configuration reference
│   └── main/A4_full.yaml              # Full RAIDNet model & training configuration
├── data/
│   ├── crack900.yaml                  # Masonry dataset specification
│   └── crack448.yaml                  # Asphalt dataset specification
├── dataset/                           # Paired RGB-T crack dataset loader
├── model/
│   ├── base/                          # Structural re-parameterized Conv-BN-GELU blocks
│   ├── modules/                       # DLSC (FiTConv2d) and frequency-cue descriptors
│   ├── backbone/dis/                  # Dual-stream trunk, SRA, HDR, and CMF modules
│   └── model.py                       # RAIDNet wrapper and strict checkpoint loader
├── scripts/                           # Evaluation, TTA inference, efficiency, and data tools
├── utils/                             # Augmentations, OHM + Dice loss, metrics, and TTA
└── train.py                           # Single-GPU and DDP training entry point
```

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
