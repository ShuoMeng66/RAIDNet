# Experiment outputs

Each ablation run writes under `experiments/<id>/`:

- `train_log.csv` — step losses; `val_*` columns only valid **after** the eval counter fix
- `best.pt` / `last.pt` — checkpoints (weights are usable even if logged val was wrong)
- `metrics_best.json` / `metrics_last.json` — from `scripts/reeval_checkpoints.py`
- `best_reeval.pt` — better of best/last by recomputed `val_score`
- `../ablation_summary.csv` — paper-facing ablation table

## Invalid historical val metrics

If `train_log.csv` shows locked `val_f1=0.500000` and `val_iou=0.333333` for every eval,
those numbers came from a bug (`tp = fp = fn = tn = zeros(...)` shared tensor) and must **not**
appear in the paper. Training losses and saved weights are still valid — re-evaluate:

```bash
python scripts/reeval_checkpoints.py --data data/config/crack900.yaml --device 0
```

## Ablation meaning

| Run | Backbone | HIREG | curriculum |
|-----|----------|-------|------------|
| A0-baseline-no-hireg | prior work AER | off | off |
| A0-curriculum | prior work AER | off | on |
| A1-hireg | prior work AER | on | off |
| A1-hireg-curriculum | prior work AER | on | on |
