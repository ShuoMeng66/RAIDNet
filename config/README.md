# Method / ablation configs (`--config`)

| File | HIREG | curriculum | `fit_conv_mode` | Meaning |
|------|-------|------------|-----------------|---------|
| `A0-baseline-no-hireg.yaml` | off | off | classic | AER backbone baseline |
| `A0-curriculum.yaml` | off | on | classic | + industrial curriculum |
| `A1-hireg.yaml` | on | off | **sewn** | + HIREG + Sewn-FiTConv |
| `A1-hireg-curriculum.yaml` | on | on | **sewn** | full RAID recipe |

- **classic**: legacy deformable FiTConv (compatible with existing A0 checkpoints).
- **sewn**: topology gate × H/V knot weave (+ optional FiT refine) — RAID encoder change.

Dataset YAMLs: [`../data/config/`](../data/config/).

Old `train_log.csv` `val_*` with locked `0.5 / 0.333` is invalid; use
`python scripts/reeval_checkpoints.py ...` → `experiments/ablation_summary.csv`.
Note: A1 sewn checkpoints are **not** weight-compatible with classic A1 runs;
reeval of *old* A1 ckpts needs `fit_conv_mode: classic` temporarily or rebuild.
