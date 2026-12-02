# RAIDNet: Residual-Aware Inter-modal Detail Network for RGB-T Crack Segmentation

Official implementation of the paper *RAIDNet: Residual-Aware Inter-modal Detail Network for RGB-T Crack Segmentation*, submitted to *Automation in Construction*.

This repository contains the **source code**. Pretrained weights for both datasets (all baselines and all ablation settings) are provided in the [Releases](../../releases) section, with per-file names such as `Masonry_RAIDNet.pt` and `Asphalt_DeepLabV3_RGB.pth`.

> The datasets used in this study are publicly available from their respective sources. No dataset is redistributed here.

## Environment

```bash
python >= 3.10
pip install -r requirements.txt
```

Main dependencies: PyTorch (>= 2.0), NumPy, Pillow, PyYAML, tqdm, gdown, SciPy.

## Data

Prepare the two RGB-T crack datasets under `data/data/`:

```
data/data/crack900/{train,val}/        # masonry structures
data/data/asphalt/{train,val}/         # asphalt pavement
```

Each sample consists of an RGB image, a thermal infrared image, and a binary crack mask. Dataset paths and splits are configured in `data/crack900.yaml` and `data/crack448.yaml`.

## Training

The full RAIDNet configuration is `config/main/A4_full.yaml`; the other YAML files under `config/main/`, `config/dlsc/`, `config/sra/`, and `config/hdr/` correspond to the ablation settings reported in the paper.

```bash
# full model on Crack900
python train.py --config config/main/A4_full.yaml --data data/crack900.yaml --seed 42

# full model on asphalt
python train.py --config config/main/A4_full.yaml --data data/crack448.yaml --seed 42

# quick synthetic smoke test (no data needed)
python train.py --config config/main/A4_full.yaml --smoke
```

Use `--output-dir` to isolate runs, and `--epochs` to override the epoch count in the YAML.

## Using the released weights

```python
import torch
from model.model import build_model, load_raid_state_dict

ckpt = torch.load("Masonry_RAIDNet.pt", map_location="cpu", weights_only=False)
model = build_model(ckpt["cfg"]["backbone"])
load_raid_state_dict(model, ckpt["model"], strict=True)
model.eval()

x = torch.randn(1, 6, 512, 512)   # RGB (3ch) concatenated with repeated thermal (3ch)
mask = model(x)                   # (1, 1, 512, 512)
```

## Method-to-code map

| Paper component | Code location | Config switch |
|---|---|---|
| Direction-aware Local Sampling Convolution (DLSC) | `model/backbone/dis/dlsc.py` | `use_dlsc`, `use_directional_dlsc` |
| Selective Residual Allocation (SRA) | `model/backbone/dis/dis.py` (`ResidualCalibrationGate`, evidence routing) | `use_sra`, `sra_direction_mode`, `use_residual_calibration` |
| Hierarchical Detail Refinement (HDR) | `model/backbone/dis/dis.py` (`CrackLayerRefineBlock`) | `use_hdr`, `hdr_mode` |
| Conflict-guided Mask Fusion (CMF) | `model/backbone/dis/dis.py` (`ConflictGuidedFusionHead`) | `fusion_mode: conflict_guided` |

The dual-stream encoder/decoder skeleton is implemented in `model/backbone/dis/dis.py` and assembled by `model/backbone/dis/builder.py`.

## Citation

If you use this code, please cite the corresponding paper (to be updated with the final bibliographic details upon publication).
