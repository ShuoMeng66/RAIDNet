# RAIDNet: Residual-Aware Inter-modal Detail Network for RGB-T Crack Segmentation

Official implementation of the paper *RAIDNet: Residual-Aware Inter-modal Detail Network for RGB-T Crack Segmentation*, submitted to *Automation in Construction*.

RAIDNet addresses cross-modal contamination in RGB–T crack segmentation with three components: a Direction-aware Local Sampling Convolution (DLSC) that adapts sampling locations to local crack evidence, a Selective Residual Allocation (SRA) module that regulates residual propagation during interaction, and a Hierarchical Detail Refinement (HDR) module that recovers weak crack details between interaction stages.

| Paper | Weights (Releases) | Environment |
|---|---|---|
| *Automation in Construction* (under review) | [weights-v1](../../releases/tag/weights-v1) | Python ≥ 3.10, PyTorch ≥ 2.0 |

## Installation

```bash
git clone https://github.com/ShuoMeng66/RAIDNet.git
cd RAIDNet
pip install -r requirements.txt
```

Main dependencies: PyTorch (>= 2.0), NumPy, Pillow, PyYAML, tqdm, gdown, SciPy.

## Dataset

The study uses two public RGB–T crack datasets: **Crack900** (masonry structures) and **Crack448** (asphalt pavement). They are available from their original sources and are **not redistributed here**.

Place the prepared data under `data/data/`:

```
data/data/crack900/{train,val}/    # RGB, thermal, and binary crack mask
data/data/crack448/{train,val}/
```

Dataset paths, splits, and batch settings are defined in `data/crack900.yaml` and `data/crack448.yaml`. `scripts/prepare_crack448_repo_format.py` converts the raw Crack448 release into the expected folder layout.

## Quick start with released weights

Pretrained checkpoints for RAIDNet and all reproduced baselines are in [Releases](../../releases), named `<Dataset>_<Model>[_<modality>].pth` (e.g., `Masonry_RAIDNet.pt`, `Asphalt_DeepLabV3_RGB.pth`). The two RAIDNet checkpoints are also tracked with Git LFS in `Masonry/` and `Asphalt/`.

```python
import torch, yaml
from model.model import build_model, load_raid_state_dict

cfg = yaml.safe_load(open("config/main/A4_full.yaml", encoding="utf-8"))
model = build_model(cfg["backbone"])

ckpt = torch.load("Masonry_RAIDNet.pt", map_location="cpu", weights_only=False)
load_raid_state_dict(model, ckpt["model"], strict=True)
model.eval()

x = torch.randn(1, 6, 256, 256)   # RGB (3ch) + thermal repeated to 3ch
mask = model(x)                   # (1, 1, 256, 256)
```

## Training and evaluation

`config/main/A4_full.yaml` is the full RAIDNet configuration; the YAML files under `config/main/`, `config/dlsc/`, `config/sra/`, and `config/hdr/` reproduce the ablations in the paper. See [`config/README.md`](config/README.md) for the configuration index.

```bash
# Train the full model (single GPU)
python train.py --config config/main/A4_full.yaml --data data/crack900.yaml --device 0

# Multi-GPU training (4 GPUs)
CUDA_VISIBLE_DEVICES=0,1,2,3 torchrun --nproc_per_node=4 \
  train.py --config config/main/A4_full.yaml --data data/crack900.yaml

# Synthetic smoke test (no dataset required)
python train.py --config config/main/A4_full.yaml --smoke

# Re-evaluate saved ablation checkpoints
python scripts/reeval_checkpoints.py --data data/crack900.yaml --device 0
```

Use `--output-dir` to isolate runs and `--epochs` to override the epoch count.

## Method-to-code map

| Paper component | Code location | Config switch |
|---|---|---|
| Direction-aware Local Sampling Convolution (DLSC) | `model/backbone/dis/dlsc.py` | `use_dlsc`, `use_directional_dlsc` |
| Selective Residual Allocation (SRA) | `model/backbone/dis/dis.py` (`ResidualCalibrationGate`, evidence routing) | `use_sra`, `sra_direction_mode`, `use_residual_calibration` |
| Hierarchical Detail Refinement (HDR) | `model/backbone/dis/dis.py` (`CrackLayerRefineBlock`) | `use_hdr`, `hdr_mode` |
| Conflict-guided Mask Fusion (CMF) | `model/backbone/dis/dis.py` (`ConflictGuidedFusionHead`) | `fusion_mode: conflict_guided` |

The dual-stream encoder/decoder skeleton is in `model/backbone/dis/dis.py`, assembled by `model/backbone/dis/builder.py`. The 6-channel input is formed by concatenating the RGB image with the thermal image repeated to three channels.

## Repository layout

```
config/     model and ablation configurations (see config/README.md)
data/       dataset yaml files (data itself is not included)
dataset/    RGB-T crack dataset loaders
model/      RAIDNet implementation and building blocks
scripts/    data preparation, inference, efficiency, and evaluation utilities
utils/      augmentations, losses, metrics, TTA helpers
train.py    training entry point (single GPU / DDP)
```

## Citation

If you use this code or the released weights, please cite the corresponding paper. Full bibliographic details will be added upon publication.

## License

Released for academic research use. Please refer to the paper for terms of use.
