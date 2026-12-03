# RAIDNet

This is the official PyTorch implementation of **"RAIDNet: Residual-Aware Inter-modal Detail Network for RGB-T Crack Segmentation"**.

## Installation

```bash
git clone https://github.com/ShuoMeng66/RAIDNet.git
cd RAIDNet
git lfs pull
pip install -r requirements.txt
```

## Datasets & Pretrained Weights

- **Masonry Structure Dataset (Crack900)**: [Mendeley Data](https://data.mendeley.com/datasets/kz84t85z66/1)
- **Asphalt Pavement Dataset**: [Zenodo](https://doi.org/10.5281/zenodo.11624965)
- **Pretrained Weights**: Available in [`weight/`](weight) (`Masonry_RAIDNet.pt`, `Asphalt_RAIDNet.pt`) and [Releases](https://github.com/ShuoMeng66/RAIDNet/releases/tag/weights-v1).

## Usage

```bash
# Training
python train.py --config config/RAIDNet.yaml --data data/crack900.yaml --device 0

# Evaluation
python scripts/eval.py --ckpt weight/Masonry_RAIDNet.pt --data data/crack900.yaml --device 0

# Inference
python scripts/infer.py --ckpt weight/Masonry_RAIDNet.pt --rgb path/to/rgb.png --thermal path/to/thermal.png --out pred.png
```
