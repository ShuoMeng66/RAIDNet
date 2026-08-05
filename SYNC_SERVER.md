# Server sync (no git)

Copy these paths onto the server RAIDNet root (**overwrite**). Do **not** overwrite `experiments/*/best.pt|last.pt` unless you intend to discard them.

## Must sync

```text
model/                          # entire directory (aer rename + Sewn-FiTConv)
utils/eval_loop.py
train.py
scripts/reeval_checkpoints.py
scripts/run_ablation.py
scripts/selfcheck.py
config/
README.md
```

Optional: `experiments/README.md`, `SYNC_SERVER.md`

## After sync

```bash
conda activate raidnet
cd /data/RongjiE-CHEN/RAIDNet
python scripts/selfcheck.py
python train.py --config config/A1-hireg-curriculum.yaml --data data/config/crack900.yaml --smoke --device 0
```

### Old checkpoints (pre-Sewn FiTConv)

Sewn-FiTConv **changes weights** — old `best.pt`/`last.pt` will not load with `fit_conv_mode: sewn`.

- To **reeval old weights**: temporarily set `fit_conv_mode: classic` in the matching yaml, then:
  `python scripts/reeval_checkpoints.py --data data/config/crack900.yaml --device 0`
- To **train the new RAID stack**: keep `fit_conv_mode: sewn` and re-run ablation (new experiments dirs recommended).

## What changed (summary)

1. Eval bugfix (independent tp/fp/fn/tn).
2. `model/backbone/rifter` → `model/backbone/aer` (neutral name).
3. FiTConv → Sewn-FiTConv (topology gate + H/V knots + weave + residual); classic kept for reeval.
4. HIREG under `model/raid/`; legacy `model/module/*` shims.
