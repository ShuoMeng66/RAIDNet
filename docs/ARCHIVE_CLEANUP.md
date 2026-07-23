# Desktop → D:\RIFTERNet archive cleanup log

Date: 2026-07-23

## Completeness audit (before delete)

| Desktop source | Archive destination | Status |
|----------------|---------------------|--------|
| ACLCM core (`model/dataset/utils/config/scripts/tests/docs/adapters` + root py/md) | `code/` | OK (file counts match) |
| ACLCM `实验/` | `experiments/` | OK 74=74 |
| ACLCM `output/` | `results/ablation_archive/` | OK |
| ACLCM `seed525/` | `results/seed525/` | OK |
| ACLCM `复现exp/` | `results/baselines/` | OK |
| ACLCM `AAAI_commit/` | `submission/AAAI_commit/` | OK (only `__pycache__` omitted) |
| ACLCM `tmp_crack900_upload.tar` | `data/crack900_upload.tar` | OK byte-identical |
| ACLCM `.git/` | `code/.git/` | Copied (repo had **no commits** on Desktop) |
| Desktop `output/` | `results/full_M_series/` | OK |
| Desktop `outputs/` | `results/outputs_legacy/` | OK |
| Desktop `outputs1/` | `checkpoints/from_outputs1/` | OK 601 files, 28×`.pt` |
| Desktop `outputs_new/` | `results/thr04_new/` | OK |
| Desktop `output_crack448/` | `results/crack448/` | OK |
| Desktop `M11a-*-Crack448*` | `results/crack448_runs/` | OK |
| Desktop `AAAI_sup/` + `.zip` | `submission/` | OK |
| Desktop `paper/` | `paper/clean_latex/` | OK |
| `paper_xj/aaai27` essentials | `paper/aaai27/` + `paper/upload/` | OK |
| `paper_xj/paper` figure dumps | `paper/figure_sources/` | OK (~987 MB) |
| `paper_xj` IEEE tex | `paper/ieee-draft/` | OK (PDFs pruned) |
| `RIFTER.pdf` | `paper/RIFTER.pdf` | OK |

### Intentionally discarded (not needed in canonical tree)

- ACLCM `tmp_pretrained/`, `tmp_segformer_upload.tar`, `tmp_adapters_upload.tar`
- ACLCM `_tmp_pptx*`, `_tmp_skill_install`, `__pycache__`, `.pytest_cache`
- AAAI `_qa*` / `_layout_*` screenshot dirs; intermediate `main_r2`…`main_r20` PDFs
- ACLCM / paper_xj `.cursor` / `.claude` IDE caches (skills distilled into `ocr_kb/`, `aaai-skill/`)

## Desktop paths removed after archive

(Listed for recovery reference — copies live under `D:\RIFTERNet`.)

1. `C:\Users\MR\Desktop\ACLCM`
2. `C:\Users\MR\Desktop\AAAI_sup`
3. `C:\Users\MR\Desktop\AAAI_sup.zip`
4. `C:\Users\MR\Desktop\output`
5. `C:\Users\MR\Desktop\outputs`
6. `C:\Users\MR\Desktop\outputs1`
7. `C:\Users\MR\Desktop\outputs_new`
8. `C:\Users\MR\Desktop\output_crack448`
9. `C:\Users\MR\Desktop\M11a-BEAER-CGLRv2-L3-Crack448`
10. `C:\Users\MR\Desktop\M11a-BEAER-CGLRv2-L3-Crack448-Topo`
11. `C:\Users\MR\Desktop\paper`
12. `C:\Users\MR\Desktop\paper_xj`
13. `C:\Users\MR\Desktop\RIFTER.pdf`

## Post-cleanup workspace

Canonical root: **`D:\RIFTERNet`**  
See root `README.md` for open-source and journal resubmission workflows.
