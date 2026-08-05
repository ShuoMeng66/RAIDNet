# RAID-Net

**R**obust **A**daptive **I**nfrared-**D**ominant Network — RGB–IR segmentation.

```text
RGB+IR ? [RAID] HIREG ? [Backbone] Sewn-FiTConv ? AER routing ? conflict fusion ? head
```

**RAID claims**

- **HIREG** frontend (`model/raid/`)
- **Sewn-FiTConv**: topology gate × (H-knot ? V-knot) weave + residual (`model/backbone/aer/fitconv.py`)
- Industrial curriculum + OHM / train–eval stack

**Shared trunk:** dual-stream AER under [`model/backbone/aer/`](model/backbone/aer/) (cite prior AER work; folder is neutrally named `aer`, not a third-party product name).

## Layout

```text
RAIDNet/
  train.py
  model/
    raid/                 # HIREG + RAIDFrontend
    backbone/aer/         # AER trunk + Sewn/Classic FiTConv
    module/               # legacy shims
  config/ data/ dataset/ utils/ scripts/
  SYNC_SERVER.md          # files to copy when server has no git
```

## Train / ablation

```bash
python train.py --config config/A1-hireg-curriculum.yaml --data data/config/crack900.yaml --smoke --device 0
python scripts/run_ablation.py --data data/config/crack900.yaml --epochs 200 --device 0
```

| Config | HIREG | curriculum | `fit_conv_mode` |
|--------|-------|------------|-----------------|
| A0-baseline-no-hireg | off | off | sewn |
| A0-curriculum | off | on | sewn |
| A1-hireg | on | off | sewn |
| A1-hireg-curriculum | on | on | sewn |

Set `fit_conv_mode: classic` only to reload **pre-Sewn** checkpoints for reeval.

## Eval note

Old logs with locked `val_f1=0.5` came from a shared-tensor bug (fixed in `utils/eval_loop.py`). Prefer `scripts/reeval_checkpoints.py` for classic-weight reeval; **Sewn models need a fresh train**.
