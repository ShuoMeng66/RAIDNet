# RAIDNet Weights

Pretrained weights for RAIDNet and all reproduced baselines. **Source code is not released.**

The two RAIDNet checkpoints are tracked with Git LFS in this repository for quick access:

- `Masonry/RAIDNet_best.pt` -- masonry structure (Crack900), seed 42.
- `Asphalt/RAIDNet_best.pt` -- asphalt pavement (Crack448), seed 42.

All 31 per-model weights (RAIDNet + reproduced baselines across RGB / RGBT / Thermal
modalities) are provided as individual files in the [Releases](../../releases) section,
named `<Dataset>_<Model>[_<modality>].pth`. One random seed is released.
See the paper for training details.
