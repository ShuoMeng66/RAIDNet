# Model Configuration

`config/main/A4_full.yaml` defines the complete **RAIDNet** architecture and training/evaluation protocol used in the paper:

- **`backbone`**: Dual-stream encoder-decoder (`channels: [24, 48, 96, 192]`, `bottleneck_channels: 384`) with Direction-aware Local Sampling Convolution (**DLSC**), Selective Residual Allocation (**SRA** at decoder stages `D4`, `D3`, `D2` with Sinkhorn residual calibration), Hierarchical Detail Refinement (**HDR** at `D3` and `D2`), structural re-parameterization, and Conflict-guided Mask Fusion (**CMF**).
- **`train`**: 200-epoch Adam optimization (`lr: 1e-4`, `weight_decay: 1e-4`), online hard-pixel BCE (`keep_ratio: 0.25`) + global Dice loss, and paired geometric augmentations.
- **`eval`**: Binary probability threshold `0.4` and `mDice` checkpoint selection under the two-class (`{background, crack}`) segmentation protocol.

Dataset paths, image resolution (`512x512`), and loader settings are specified separately in `data/crack900.yaml` (masonry structures) and `data/crack448.yaml` (asphalt pavement) and merged with `config/main/A4_full.yaml` at runtime.
