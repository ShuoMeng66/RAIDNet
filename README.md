# RIFTER-Net

RGB–T pavement crack segmentation with selective cross-modal writes  
(**FiTConv → ACMA → CGLR**).

| | |
|---|---|
| Paper name | **RIFTER-Net** |
| Dev / repo name (legacy) | ACLCM |
| Target venue | AAAI-27 (under review) |
| Archive root | `D:\RIFTERNet` |
| Archived | 2026-07-23 |

This repository is the **canonical project home** after Desktop cleanup. Use it for (1) camera-ready / open-source after AAAI decisions, (2) rebuttal or revision, (3) journal resubmission.

---

## Quick map

```text
D:\RIFTERNet\
├── README.md                 ← you are here
├── docs/                     naming map, ablation design, ACLCM README
├── code/                     full training code + git history (from ACLCM)
├── experiments/              paper-facing YAMLs & run scripts (原 实验/)
├── results/                  metrics, maps, baseline packs (summary.json …)
├── checkpoints/              trained weights (.pt), mainly from_outputs1/
├── data/                     Crack900 tar + README_DATA.md
├── paper/
│   ├── aaai27/               AAAI-27 LaTeX + notes + locked PDFs
│   ├── upload/               OpenReview main PDF
│   ├── ieee-draft/           earlier IEEE-style EN/ZH draft
│   ├── clean_latex/          slim Desktop/paper copy
│   └── figure_sources/       motivation/qualitative/routing selection dumps
├── submission/               anonymous AAAI_commit / AAAI_sup / OpenReview zips
├── ocr_kb/                   typesetting skill + PDF dialog notes
└── aaai-skill/               venue skill + submission dialog notes
```

---

## Locked paper numbers (do not drift)

| Split | Protocol | Score |
|-------|----------|-------|
| **Crack900** | five-seed `{42,525,528,25,24}`, thr=0.40 | **77.23±0.39 / 70.76±0.65** mIoU/F1 （+2.92 / +5.01 vs cited SPMFNet 74.31 / 65.75） |
| **Crack448** | three-seed | **88.93±0.27 / 80.06±0.44** Dice/IoU（P/Spec 89.29 / 99.43） |
| IRFusionFormer | published (keep bold in table) | 90.01 / 81.83 |

Metric rule: `summary.json` → `best_metrics.val_*` only.  
Name map: paper **Ours / RIFTER-Net / A3** ≈ code **`M11a-BEAER-CGLRv2-L3`** — see `docs/NAMING_MAP.md` and `docs/MAPPING.md`.

Upload PDF: `paper/upload/RIFTER-Net_AAAI27_anonymous.pdf` (6 pages, anonymous).

---

## Day-to-day commands

```bash
cd D:\RIFTERNet\code
pip install -r requirements.txt

# train / eval (paths inside YAML must point to local data)
python main.py --config config/M11a-BEAER-CGLRv2-L3.yaml

# paper seed configs also live under:
#   experiments/config/
#   submission/rifter-net/config/rifter-net-seed*.yaml
```

Data: unpack `data/crack900_upload.tar` and edit `data_root` in YAML.  
See `data/README_DATA.md`. Crack448 layout notes: `code/docs/CRACK448_TRAIN.md`.

Checkpoints: `checkpoints/from_outputs1/` (primary vault).  
Submission single ckpt: `submission/AAAI_commit/checkpoints/rifter-net-seed42-best.pt`.

---

## After AAAI acceptance — open source checklist

1. **Create public repo** from `code/` (git scaffold copied from ACLCM; Desktop repo had **no commits** — make an initial clean commit before first push). Prefer project name `rifter-net`.
2. **Sanitize before push**
   - Remove absolute paths / usernames (`RongjiE`, local Desktop paths) from configs, logs, READMEs.
   - Do **not** publish raw proprietary datasets; ship loaders + download/cite instructions only.
   - Decide which `.pt` to release (seed42 best vs full multiseed). Large weights → GitHub Release / Zenodo, not git LFS spam.
3. **Minimal public layout (recommended)**
   ```text
   rifter-net/
     README.md  LICENSE  CITATION.cff  requirements.txt
     main.py  model/  dataset/  utils/  config/
     scripts/run_seeds.sh
     (optional) checkpoints via release assets
   ```
   Start from `submission/AAAI_sup/rifter-net/` or `submission/AAAI_commit/`, then merge any needed extras from `code/`.
4. **Paper PDF / code DOI**: update camera-ready + OpenReview / AAAI Press instructions; add model card + reproduce table (Crack900 five-seed, thr=0.40).
5. **License**: root `code/LICENSE` — confirm with coauthors before public release.

Anonymous submission zip (already packed): `submission/supplements/AAAI_sup.zip`.

---

## Journal resubmission (post-AAAI)

1. **Base text**: `paper/aaai27/` is the AAAI manuscript; `paper/ieee-draft/` is the older IoTJ-style line (different title/metrics — **do not mix numbers**).
2. **Typical journal delta**
   - Expand related work + method details (use Technical Supplement as draft appendix).
   - Add/restore longer ablations from `results/` (A0–A3, M-series, efficiency).
   - Revisit Crack448 narrative; keep recipe honesty vs published IRFusionFormer.
   - Refresh figures from `paper/figure_sources/` (`final_selection.yaml`, `final_figures_manifest.json`).
3. **Recompile AAAI sources**
   ```bash
   cd paper/aaai27
   pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
   ```
4. **When changing claims**: re-aggregate from `results/**/summary.json` (`best_metrics.val_*`); update Abstract / Intro / Exp / Conclusion / tables together.
5. **Venue routing**: use `aaai-skill/` for AAAI culture notes; for IEEE journals, adapt `ieee-draft/` structure and page budget separately.

Dialog / process notes: `aaai-skill/project/AAAI27_SUBMISSION_CONTEXT.md`, `ocr_kb/project/PAPER_PDF_CONTEXT.md`.

---

## Results index

| Path | Contents |
|------|----------|
| `results/ablation_archive/` | Paper A0–A3 archive + `MAPPING.md` |
| `results/seed525/` | Seed-525 thr04 runs |
| `results/thr04_new/` | Desktop `outputs_new` |
| `results/full_M_series/` | Full M-ladder summaries |
| `results/outputs_legacy/` | Older `outputs/` |
| `results/baselines/` | CMNeXt / IRFusionFormer repro pack |
| `results/crack448/` + `crack448_runs/` | Crack448 runs (incl. M11a / Topo) |

---

## What was intentionally not kept as “active junk”

SegFormer tmp tars / `tmp_pretrained`, PPTX temp dirs, AAAI `_qa*` page screenshots, and intermediate `main_r2`…`main_r20` PDFs were not treated as the canonical tree (final PDFs + sources are under `paper/aaai27` and `paper/upload`).

Desktop originals were removed after a completeness audit — see `docs/ARCHIVE_CLEANUP.md`.

---

## Citation (draft)

```bibtex
@inproceedings{rifternet2027aaai,
  title={RIFTER-Net: Selective Cross-Modal Writes for RGB-T Pavement Crack Segmentation},
  author={Chen, Rongjie and Ai, Yandi and Xu, Xuesong and Chen, Zhenghua},
  booktitle={Proceedings of AAAI},
  year={2027},
  note={Under review / update upon acceptance}
}
```

Update authors/year/venue on acceptance.
