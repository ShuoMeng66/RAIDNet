# RAID-Net

**R**obust **A**daptive **I**nfrared-**D**ominant Network — RGB–IR segmentation with a HIREG front-end on top of a **RIFTER-Net AER backbone**.

```text
RGB‖IR → [RAID] HIREG → [RIFTER] FiTConv encoders → AER evidence routing → conflict fusion → head
```

- **RAID novelty:** HIREG frontend, industrial corruption curriculum, OHM / train–eval stack.
- **Backbone (cite RIFTER-Net):** vendored under [`model/backbone/rifter/`](model/backbone/rifter/) (`make_budgeted_event_aer_calibrated`, evidence routing — not STMB/TVRB).

## Layout

```text
RAIDNet/
  train.py
  requirements.txt
  model/
    model.py                 # RAIDNet wrapper
    raid/                    # HIREG + RAIDFrontend (this work)
    backbone/rifter/         # vendored RIFTER AER backbone
    module/                  # thin import shims (legacy paths)
  data/
    data/                    # crack900, crack448, pst900, fmb (not in git)
    config/                  # dataset YAML
  config/                    # method / ablation YAML
  dataset/
  utils/
  scripts/
```

## Setup

```bash
# Linux / WSL
bash scripts/deploy/setup_env.sh

# Windows
scripts\deploy\setup_env.bat
```

Or: `pip install -r requirements.txt` (install a CUDA build of `torch` matching your driver).

## Data

```powershell
python scripts\prepare_all_datasets.py
python scripts\verify_data_layout.py
```

## Train (single-GPU)

```powershell
python train.py --config config\A1-hireg-curriculum.yaml --data data\config\crack900.yaml --smoke --device 0
python train.py --config config\A1-hireg-curriculum.yaml --data data\config\crack900.yaml --epochs 200 --device 0
```

## Augment, OHM, Val

- Train aug: [`utils/augment.py`](utils/augment.py) (`train.augment`)
- TTA: [`utils/tta.py`](utils/tta.py) (`eval.tta`; **not** used during train val)
- OHM: [`utils/ohm.py`](utils/ohm.py) (`train.ohm`)
- Val / best: [`utils/eval_loop.py`](utils/eval_loop.py) — every `train.eval_every_epochs` (default 5); selects by `val_f1` / `val_miou`

## Ablation

| Config | HIREG | curriculum | Meaning |
|--------|-------|------------|---------|
| `A0-baseline-no-hireg` | off | off | RIFTER-Net backbone |
| `A0-curriculum` | off | on | + industrial curriculum |
| `A1-hireg` | on | off | + HIREG |
| `A1-hireg-curriculum` | on | on | full RAID recipe |

```bash
# tmux: run all four
python scripts/run_ablation.py --data data/config/crack900.yaml --epochs 200 --device 0
```

### Re-evaluate checkpoints (after eval bugfix)

Old logs may show locked `val_f1=0.5` / `val_iou=1/3` from a shared-tensor counter bug.
Do **not** use those numbers in the paper. Recompute:

```bash
python scripts/reeval_checkpoints.py --data data/config/crack900.yaml --device 0
```

Writes `experiments/ablation_summary.csv`, per-run `metrics_{best,last}.json`, and `best_reeval.pt`.
