# 本轮实验配置（2026-10-18）

旧配置已全部移除。`plan.yaml` 是本轮唯一训练清单，包含 **12 种结构、32 次全新训练**；保底为前两阶段的 **22 次**。对比实验结果只保留，不重跑，不作为本轮消融记录。

| 组别 | ID | 配置含义 | 种子 |
|---|---|---|---|
| 主消融 | A0 | 基础双不流 B | 42、2024、3407 |
| 主消融 | A1 | B + SRA | 42、2024、3407 |
| 主消融 | A2 | B + DLSC | 42、2024、3407 |
| 主消融 | A3 | B + DLSC + SRA | 42、2024、3407 |
| 主消融 | A4 | 完整模型，HDR@L2+L3 | 42、2024、3407 |
| DLSC 机制 | D0 | 固定五点，关闭方向混合与学习偏移 | 42、2024、3407 |
| DLSC 机制 | D1 | 固定五点 + 学习偏移 | 42、2024、3407 |
| DLSC 机制 | D2 | 方向混合，关闭学习偏移 | 42、2024、3407 |
| SRA 机制 | S0 | 两方向等分，保留抑制 | 42、2024、3407 |
| SRA 机制 | S1 | 自适应方向，关闭抑制 | 42、2024、3407 |
| HDR 层级 | H2 | 完整 DLSC、SRA，HDR 仅 L2 | 42 |
| HDR 层级 | H3 | 完整 DLSC、SRA，HDR 仅 L3 | 42 |

每个模型 YAML 均可独立交给 `train.py`，不依赖配置继承。`plan.yaml` 是调度清单，不是模型 YAML。

## 固定协议与实现

全部消融使用相同的 Crack900 划分、512×512 输入、每进程批大小 4、200 epochs、Adam（学习率与权重衰减均为 1e-4）、同步增强、困难像素 BCE + 全图 Dice。困难像素比例 0.25，至少保留 256；每 5 轮全量验证，按 mDice 选择检查点，阈值 0.40，统一关闭 TTA。所有运行须固定相同 GPU 数与有效批大小。数据路径和批大小仍由 `data/config/crack900.yaml` 提供。

所有行固定 CMF 输出头、通道、编码/解码层级与初始化规则。关闭 DLSC 后实际使用普通卷积；不会因分支类型的默认值重新启用采样。机制对照固定 K=5，固定基础点为横向 (-2,0)、(-1,0)、(0,0)、(1,0)、(2,0)，方向基、插入位置及后续投影一致。关闭的采样预测分支不参与优化，参数/计算量应按各变体实测。

S0 保留三路 softmax 的抑制量，两路门控均为 `t * (1-a_sup) / 2`。S1 直接对两个方向的 logit 做二路 softmax；更新卷积、触发量计算规则、通道门控、残差尺度和校准结构保持一致。

全部从随机初始化启动，禁止用旧消融检查点续训。每条运行保存 `resolved_config.yaml`、`run_manifest.json`、训练日志和检查点；清单记录配置指纹、数据 YAML 指纹、种子及实际模块状态。已存在输出的目录会拒绝覆盖。合成检查写入单独的 `_smoke` 目录，不能纳入结果表。

## 执行顺序

第一阶段为 12 个配置各跑 seed=42；第二阶段为主表五组补 2024、3407，共 22 次；第三阶段为五个机制变体补这两个种子，共 32 次。A4 的本轮新结果同时用于主表、DLSC 和 SRA 表，不重复训练完整模型。

### 一键连续跑完全部 32 次

在服务器项目根目录、已安装 CUDA 版 PyTorch 的训练环境中运行：

```bash
nohup python -u scripts/train_all_ablation.py --gpus 0,1,2,3 > train_all.log 2>&1 < /dev/null &
```

脚本先检查 GPU、训练/验证数据及模型开关，然后用同一组四卡依次训练全部 32 条记录。三个阶段自动衔接，运行期间不询问确认；退出 SSH 后后台进程继续运行。单次训练失败会记录并继续后续记录，最终列出失败的配置、种子和日志，并以非零状态退出。训练队列结束后自动汇总已完成的新结果，失败项保持待填。

```bash
tail -f train_all.log
```

总日志记录进度和阶段切换；每条训练的详细日志位于 `experiments/ablation/rebuild_20261018/_launcher_logs/`。执行结果清单保存为同一 campaign 目录下的 `execution_summary_*.json`。已有输出仍然拒绝覆盖，不会自动删除失败目录或加载旧检查点。

单卡训练使用 `--gpus 0`；所有实验须保持相同卡数。只预览、不训练：

```bash
python scripts/train_all_ablation.py --gpus 0,1,2,3 --dry-run
```

以下命令用于需要单独调度阶段或并行实验的情况；一键脚本不需要手动执行它们。

```bash
python scripts/check_ablation_plan.py
python scripts/run_ablation.py --dry-run
python scripts/run_ablation.py --phase 1 --devices 0 1 2 3
python scripts/run_ablation.py --phase 2 --devices 0 1 2 3
python scripts/run_ablation.py --phase 3 --devices 0 1 2 3
```

上述队列每张卡独立训练一条记录。若原协议采用多卡同步训练，所有配置统一使用下面的方式；两个设备组可并行运行，组内同步训练。

```bash
python scripts/run_ablation.py --phase 1 --nproc-per-node 4 --devices 0,1,2,3 4,5,6,7
```

从零连续执行到保底点用 `--through-phase 2`，执行全部用 `--through-phase 3`。阶段已完成后应使用下一阶段的 `--phase`，避免再次启动已有记录。可用 `--ids A4` 精确选择配置。

按组选择时，`--suite main/dlsc/sra/hdr` 分别只训练该组的 15/9/6/2 条记录，共用参考 A4 始终归属主组，机制组不会再次训练它。

## 汇总与证据边界

```bash
python scripts/summarize_ablation.py
```

汇总只接受本轮清单中的完整训练，并核查配置、种子、检查点和日志归属。对比表始终保持独立。没有新结果时，消融表仅保留待填结构，数值留空。

| 要检验的论断 | 比较 | 报告方式 | 补充指标 |
|---|---|---|---|
| SRA / DLSC / HDR 的贡献 | A0–A4，含 A3 对 A1/A2、A4 对 A3 | 三种子均值 ± 样本标准差（ddof=1） | clDice 用于主消融 |
| 方向混合与学习偏移 | D0/D1/D2/A4 | 三种子；保底时整表统一 seed=42 | clDice |
| 方向分配与抑制 | S0/S1/A4 | 三种子；保底时整表统一 seed=42 | 无裂缝样本误报像素比例、P/R/Dice |
| HDR 插入层级 | A3/H2/H3/A4 | 整表统一 seed=42 单次结果 | 不宣称多种子显著性 |

核查维度：task_type=general；evidence_type=ablation/statistical/reproducibility；failure_mode=weak-ablation；stage=planning。旧结果不再支持模块增益结论，新检查点产生后再填表和解释。

后处理须从新检查点重做采样几何、路由、HDR、预测/误差及原扰动条件的图。Boundary F1 为时间允许时的可选项。边缘盒子测试统一设备、输入、批大小、精度与后端，选择 A4、A3 和一个保留的对比模型。上述指标与部署测试不增加训练次数，当前配置文件不会自动完成这些后处理。
