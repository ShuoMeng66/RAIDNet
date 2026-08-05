# Method / ablation configs (`--config`)

A0 uses the **RIFTER-Net AER backbone** alone. A1 adds the **RAID-Net HIREG** frontend.
Curriculum / OHM are RAID training-recipe knobs (not backbone novelty).

| File | HIREG (RAID) | curriculum | Backbone |
|------|--------------|------------|----------|
| `A0-baseline-no-hireg.yaml` | off | off | RIFTER AER |
| `A0-curriculum.yaml` | off | on | RIFTER AER |
| `A1-hireg.yaml` | on | off | RIFTER AER |
| `A1-hireg-curriculum.yaml` | on | on | RIFTER AER |

Dataset YAMLs: [`../data/config/`](../data/config/).

**Important:** early `train_log.csv` `val_*` columns may be invalid if produced before the
shared `tp/fp/fn/tn` counter fix. Prefer `python scripts/reeval_checkpoints.py ...`
→ `experiments/ablation_summary.csv`.
