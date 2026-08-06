# Ablation configs

| File | HIREG | curriculum | `tkm_mode` |
|------|-------|------------|------------|
| `A0-baseline-no-hireg.yaml` | off | off | legacy |
| `A0-curriculum.yaml` | off | on | legacy |
| `A1-hireg.yaml` | on | off | knot |
| `A1-hireg-curriculum.yaml` | on | on | knot |

- Factory: `dual_stream_trunk_calibrated`
- Frontend block: `raid:` (`tie:` still accepted as alias)
- `tkm_mode: knot` = TopologicalKnotConv; `legacy` = LegacySampleConv (old deformable sampler)
