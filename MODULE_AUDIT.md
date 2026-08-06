# RAID-Net module & config audit (TIE packaging)

## Naming map (old → TIE / RAID)

| Old (prior dual-stream / AAAI-era) | Now |
|------------------------------------|-----|
| `model/backbone/aer` / rifter | `model/backbone/trunk` |
| `AERModel` | `DualStreamTrunk` |
| `AERBlock` | `ModalEvidenceRouter` (MER) |
| `FiTConv2d` / classic deformable | `LegacySampleConv` (`tkm_mode: legacy`) |
| `SewnFiTConv` | `TopologicalKnotConv` / TKM (`tkm_mode: knot`) |
| `make_budgeted_event_aer_calibrated` | `dual_stream_trunk_calibrated` |
| `ConflictGuidedFusionHead` | `ConflictAwareFusionHead` |
| `CrackLayerRefine` | `DefectLayerRefine` |
| `TopologyEvidence` | `ConnectivityPrior` |
| `tie:` yaml block | `raid:` ( `tie` kept as silent alias ) |
| `aaai_model` / `RIFTER_*` public aliases | **removed** |

## What remains (adapted trunk — cite prior dual-stream work)

Kept as the dual-stream industrial backbone (not claimed as RAID novelty):

- Dual RGB / IR encoders + bottleneck + bilinear decoder skeleton  
- `ModalEvidenceRouter` evidence routing at L4/L3/L2  
- Event trigger / residual calibration (when factory = calibrated)  
- `ConflictAwareFusionHead`  
- Connectivity / morphology helpers used inside the router  
- Re-parameterizable conv blocks (`ACRep`)

## What RAID improved / replaced

| Piece | Status |
|-------|--------|
| **HIREG** (`model/raid`) | New frontend (IR-dominant gate, FFT×wavelet, IR-fail) |
| **TKM / TopologicalKnotConv** | Replaces deformable FiT sampling with topology-gated H/V knot weave |
| **Industrial curriculum** | Train-time corruption schedule (`train.industrial_curriculum`) |
| **OHM** | Hard-pixel mining loss |
| **Eval / best selection** | Fixed GPU metrics + periodic val |
| Naming / packaging | Neutral TIE-style identifiers (no product-name folders) |

## What was cancelled (disabled / removed from build path)

| Piece | Status |
|-------|--------|
| STMB / TVRB / Fourier-STMB bridges | Removed / forced off |
| Adaptive bottleneck / stitch fusion | Forced off |
| CMO bridge / token mixer / refine head | Forced off |
| Dynamic sample (DySample) | Forced off |
| Public `RIFTER_*` / `aaai_model` factory names | Removed |
| Seam suppression | Off by default (`use_seam_suppression: false`) |

## Current ablation configs

| Config | HIREG | curriculum | `tkm_mode` | Meaning |
|--------|-------|------------|------------|---------|
| `A0-baseline-no-hireg` | off | off | **legacy** | Trunk + LegacySampleConv baseline |
| `A0-curriculum` | off | on | **legacy** | + industrial curriculum |
| `A1-hireg` | on | off | **knot** | + HIREG + TKM |
| `A1-hireg-curriculum` | on | on | **knot** | Full RAID industrial recipe |

Shared backbone flags (all four): `use_evidence_routing`, event trigger, residual calibration, defect-layer refine (`semantic_gap`), reparam, conflict fusion.

## Reload note

Old checkpoints trained under AER/FiT names **will not** load into DualStreamTrunk+TKM without conversion.  
For old weights: keep a frozen code snapshot, or retrain under the new names.
