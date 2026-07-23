# Project naming map

| Paper / submission name | Dev / ACLCM name |
|-------------------------|------------------|
| RIFTER-Net / Ours | A3-ACMA-FiTConv-CGLR ≈ `M11a-BEAER-CGLRv2-L3` |
| FiTConv | filament-aware directional convolution |
| ACMA | asymmetric cross-modal attention（开发中亦见 BEAER / AER 命名） |
| CGLR | Crack-Gap Layer Refine（常挂 L3） |

Primary mapping file (copied under results):

`D:\RIFTERNet\results\ablation_archive\MAPPING.md`

Locked paper metrics:

- Crack900 five-seed: 77.23±0.39 mIoU / 70.76±0.65 F1
- Crack448 three-seed: 88.93±0.27 Dice / 80.06±0.44 IoU
- Seeds for Crack900 claim: {42, 525, 528, 25, 24}; thr=0.40
