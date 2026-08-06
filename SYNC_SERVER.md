RAID-Net sync pack (no-git server)
=================================

Overwrite on server (do NOT overwrite experiments/*/best.pt|last.pt):

  model/                 # entire tree (trunk + TKM + raid/)
  utils/eval_loop.py
  train.py
  scripts/reeval_checkpoints.py
  scripts/run_ablation.py
  scripts/selfcheck.py
  config/
  README.md
  MODULE_AUDIT.md
  SYNC_TO_SERVER.txt

Then:

  conda activate raidnet
  cd /path/to/RAIDNet
  python scripts/selfcheck.py
  python train.py --config config/A1-hireg-curriculum.yaml --data data/config/crack900.yaml --smoke --device 0

Notes
-----
- Names are fully TIE-packaged: DualStreamTrunk / TKM / ModalEvidenceRouter (no AER/FiT/RIFTER).
- Old AER/FiT checkpoints will not load; retrain for knot-TKM + HIREG results.
- See MODULE_AUDIT.md for retained vs cancelled modules.
