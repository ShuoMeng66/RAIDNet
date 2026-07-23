# 消融实验归档映射 (Ablation Archive Mapping)

本目录把论文消融表四行对应的原始实验结果，按论文新模块名（ACMA / FiTConv / CGLR）复制归档。
**源为单数 `C:\Users\MR\Desktop\output`**（经核对，论文当前消融数字与该套一致；复数 `outputs` 为不同运行，未采用）。
原始文件保留，未移动。

## 溯源：这张表当年怎么来的（依据 `zh.pdf` 2026-05 原始中文稿）

`zh.pdf` 第 5 页是**原始 5 行消融表**（RIFTER-Net 早期版本），正文明确写：
「表 II 对所有变体统一使用阈值 0.50」「表 I（主对比）用阈值 0.40」「消融链阈值统一」。

原始 5 行表（thr=0.50），列为 AER / BEAER / FiTConv / CGLR：

| 原表变体 | AER | BEAER | FiTConv | CGLR | mIoU | F1 | clDice | break↓ | Rec |
|---|---|---|---|---|---|---|---|---|---|
| Baseline | – | – | – | – | 74.94 | 66.84 | .764 | .235 | 62.4 |
| + AER | ✓ | – | – | – | 75.50 | 67.82 | .738 | .241 | 61.4 |
| + BEAER | ✓ | ✓ | – | – | 73.68 | 64.59 | .707 | .259 | 61.2 |
| + FiTConv | ✓ | ✓ | ✓ | – | 76.40 | 69.37 | .780 | .225 | 68.0 |
| 本文 | ✓ | ✓ | ✓ | ✓ | 76.86 | 70.15 | .798 | .206 | 68.7 |

设计主链（原稿）：`E00→E01→M00→M01→M02→M06b→M06a→M11a`。
其中 `E00-RGBOnly-UNet` / `E01-IROnly-UNet` 是单模态行（属主对比表，不属消融）。

**AAAI 版把 5 行压成 4 行**：删掉 `+BEAER` 中间行，并把 AER/BEAER 统一改名 **ACMA**。
因此 AAAI 版 **`+ACMA`(75.50) = 原 `+AER` = M01**；而 M02(+BEAER,73.68) 是被删掉的那一行。

## 命名 ↔ 源实验（AAAI 4 行）

| 归档名 | 论文消融行 | 源实验 (output/) | 源配置 (config/) | 原表 thr0.5 |
|--------|-----------|------------------|------------------|-------------|
| `A0-Baseline-LateFusion` | Baseline | `M00-DualUNet-LateFusion` | `M00-DualUNet-LateFusion.yaml` | 74.94 |
| `A1-ACMA` | +ACMA (=原 +AER) | `M01-AER-Asymmetric-Late` | `M01-AER-Asymmetric-Late.yaml` | 75.50 |
| `A2-ACMA-FiTConv` | +ACMA+FiTConv | `M06b-BEAER-DSRC-SoftPerturb` | `M06b-BEAER-DSRC-SoftPerturb.yaml` | 76.40 |
| `A3-ACMA-FiTConv-CGLR` | Ours (RIFTER-Net) | `M11a-BEAER-CGLRv2-L3` | `M11a-BEAER-CGLRv2-L3.yaml` | 76.86 |

被删中间行：`+BEAER` = `M02-BEAER-Main-NoFiTConv`（原表 73.68），未进 4 行归档。

## thr=0.5 存档状态（关键）

| 归档名 | 源实验 | thr=0.5 是否落盘 | 现存 thr0.5 | best-epoch val | 说明 |
|--------|--------|------------------|-------------|----------------|------|
| `A0-Baseline` | M00 | ✗ 未落盘 | — | 74.55 | 当年 `eval.post_training` 关，thr0.5 算过没写回 |
| `A1-ACMA` | M01 | ✗ 未落盘 | — | 74.86 | 同上 |
| (未归档) +BEAER | M02 | ✗ 未落盘 | — | 74.20 | 同上 |
| `A2-ACMA-FiTConv` | M06b | ✓ 已落盘 | 76.48 | 76.48 | `post_eval.single_scale_threshold_0_5` |
| `A3-...-CGLR` | M11a | ✓ 已落盘 | 76.86 | 76.76 | 与论文 Ours 逐位吻合 |

**为什么 A0/A1 的存档数看起来偏低**：M00/M01/M02 是早期实验，配置里没有 `eval` 段，
`eval.post_training` 默认 false，`post_training_eval()` 不执行，thr=0.5 结果没写进 `summary.json`；
`best_metrics` 是训练期最优 epoch 的验证值（另一口径），自然与论文表 thr=0.5 数字不一致。
只有 M06b / M11a 当年开了 post_training，所以那两行现在还能精确复现。

## 补齐 thr=0.5 的唯一途径：在训练服务器上重训

本机（Windows，`torch 2.8.0+cpu`，无 CUDA，且**无 Crack900 数据集**）无法重评/重训。
数据集在 Linux 服务器 `/data/RongjiE-CHEN/Crack900/crack900_repo_format`。
需在该服务器上，用加了 `eval.post_training: true` 的配置重训 M00 / M01 / M02，
即可让 `summary.json` 写入 `single_scale_threshold_0_5`。重训配置见
`实验/config/retrain/`，命令见该目录说明。
注意：重训是新的随机运行，thr=0.5 数字会接近但不必逐位等于原表 74.94 / 75.50 / 73.68。

## 补充：Ours 三种子实验

`实验/config/` 下 `A3-ACMA-FiTConv-CGLR-seed{42,1,2}.yaml` 为基于 Ours(M11a) 的三种子补充配置，
用于报告均值±方差，需在服务器上运行。
