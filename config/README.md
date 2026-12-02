# Configuration index

All experiments share the same Crack900 split, 512×512 input, per-process batch size 4, 200 epochs, Adam (learning rate and weight decay 1e-4), synchronized augmentation, hard-pixel BCE + full-image Dice loss, validation every 5 epochs, and threshold 0.40. TTA is disabled during validation. Every run uses random initialization.

Pass a method YAML with `--config` and a dataset YAML with `--data`:

```bash
python train.py --config config/main/A4_full.yaml --data data/crack900.yaml --device 0
```

`config/plan.yaml` lists the full ablation campaign (configuration ids, seeds, and phases). It is a scheduling manifest, not a model configuration, and is consumed by `scripts/summarize_ablation.py` to export result tables from completed runs.

## Main ablation (`config/main/`)

| ID | Configuration | Description |
|---|---|---|
| A0 | `A0_base.yaml` | Base dual-stream model |
| A1 | `A1_sra.yaml` | + SRA |
| A2 | `A2_dlsc.yaml` | + DLSC |
| A3 | `A3_dlsc_sra.yaml` | + DLSC + SRA |
| A4 | `A4_full.yaml` | Full RAIDNet (DLSC + SRA + HDR at L2 and L3) |

## Mechanism studies

| Group | Files | Purpose |
|---|---|---|
| DLSC (`config/dlsc/`) | `D0_fixed.yaml`, `D1_offsets_only.yaml`, `D2_direction_only.yaml` | Fixed sampling / learned offsets / directional mixing |
| SRA (`config/sra/`) | `S0_equal_with_suppression.yaml`, `S1_adaptive_no_suppression.yaml` | Direction weighting and suppression variants |
| HDR (`config/hdr/`) | `H2_l2.yaml`, `H3_l3.yaml` | Refinement at level L2 / L3 only |

Each YAML is self-contained and can be passed directly to `train.py`. The switches `use_dlsc`, `use_sra`, `use_hdr`, `sra_direction_mode`, and `hdr_levels` under the `backbone` block control the corresponding modules.
