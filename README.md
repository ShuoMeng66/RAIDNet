# RAID-Net

**R**obust **A**daptive **I**nfrared-**D**ominant Network — industrial RGB–IR defect segmentation (TIE-oriented).

```text
RGB+IR → HIREG → TKM encoders → ModalEvidenceRouter → ConflictAwareFusion → head
```

| Claim | Where |
|-------|--------|
| HIREG frontend | `model/raid/` |
| TKM (Topological Knot Module) | `model/backbone/trunk/tkm.py` |
| DualStreamTrunk + MER | `model/backbone/trunk/` |
| Curriculum + OHM + eval | `train.py` / `utils/` |

See [`MODULE_AUDIT.md`](MODULE_AUDIT.md) for retained / improved / cancelled modules vs prior dual-stream code.

## Layout

```text
RAIDNet/
  train.py
  model/
    raid/                 # HIREG
    backbone/trunk/       # DualStreamTrunk + TKM (no AER/FiT/RIFTER names)
    module/               # thin shims
  config/  data/  dataset/  utils/  scripts/
  MODULE_AUDIT.md
  SYNC_TO_SERVER.txt
```

## Train

```bash
python scripts/selfcheck.py
python train.py --config config/A1-hireg-curriculum.yaml --data data/config/crack900.yaml --smoke --device 0
python scripts/run_ablation.py --data data/config/crack900.yaml --epochs 200 --device 0
```

| Config | HIREG | curriculum | TKM |
|--------|-------|------------|-----|
| A0-baseline-no-hireg | off | off | legacy |
| A0-curriculum | off | on | legacy |
| A1-hireg | on | off | knot |
| A1-hireg-curriculum | on | on | knot |
