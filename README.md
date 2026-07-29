# RAID-Net

**R**obust **A**daptive **I**nfrared-**D**ominant Network — RGB–IR segmentation with HIREG front-end.

```text
RGB‖IR → HIREG → FiTConv encoders → AER evidence routing → conflict fusion → head
```

Backbone factory locked to `make_budgeted_event_aer_calibrated` (**evidence routing**, not STMB/TVRB).

## Layout

```text
RAIDNet/
  train.py
  requirements.txt
  model/           # model.py + module/ (HIREG + backbone)
  data/
    data/          # crack900, crack448, pst900, fmb
    config/        # dataset YAML
  config/          # method / ablation YAML
  dataset/         # dataloaders
  utils/           # loss, metrics, noise
  scripts/
    deploy/        # setup_env.sh / .bat
```

## Setup

```bash
# Linux / WSL
bash scripts/deploy/setup_env.sh

# Windows
scripts\deploy\setup_env.bat
```

Or: `pip install -r requirements.txt`

## Data

```powershell
python scripts\prepare_all_datasets.py
python scripts\verify_data_layout.py
```

## Train (single-GPU)

```powershell
python train.py --config config\A1-hireg-curriculum.yaml --data data\config\crack900.yaml --smoke
python train.py --config config\A1-hireg-curriculum.yaml --data data\config\crack900.yaml
python train.py --config config\A0-baseline-no-hireg.yaml --data data\config\pst900.yaml --max-steps 2
```

## Augment & TTA

- Train aug: [`utils/augment.py`](utils/augment.py) — flip / rot90 / scale / RGB–IR photometric（`train.augment`）
- TTA: [`utils/tta.py`](utils/tta.py) — hflip / vflip / rot90 / multi-scale average（`eval.tta`；训练期 val **不用** TTA）
- OHM: [`utils/ohm.py`](utils/ohm.py) — Online Hard Mining on pixel CE/BCE（`train.ohm`）
- Val / best: [`utils/eval_loop.py`](utils/eval_loop.py) — GPU 侧累计指标；默认每 **5** epoch 验证一次（`train.eval_every_epochs`），末轮强制；按 `val_f1`（二值）/`val_miou`（多类）写 `best.pt` + `last.pt`

```powershell
python scripts\infer_tta.py --config config\A1-hireg-curriculum.yaml
```

## Ablation

| Config | HIREG | curriculum |
|--------|-------|------------|
| `A0-baseline-no-hireg` | off | off |
| `A0-curriculum` | off | on |
| `A1-hireg` | on | off |
| `A1-hireg-curriculum` | on | on |
