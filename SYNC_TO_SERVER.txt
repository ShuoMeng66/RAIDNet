RAID-Net sync pack (no-git server)
=================================

Overwrite these paths on the server (do NOT overwrite experiments/*/best.pt|last.pt):

  model/                 # entire tree (aer + Sewn-FiTConv + raid/)
  utils/eval_loop.py
  train.py
  scripts/reeval_checkpoints.py
  scripts/run_ablation.py
  scripts/selfcheck.py
  config/
  README.md
  SYNC_SERVER.md
  SYNC_TO_SERVER.txt

Then:

  conda activate raidnet
  cd /path/to/RAIDNet
  python scripts/selfcheck.py

Notes
-----
- Old train_log val_f1=0.5 was a shared-tensor eval bug; ignore those numbers.
- Default fit_conv_mode is sewn (new RAID operator). Old ckpts need fit_conv_mode: classic to load.
- Fresh ablation train required for Sewn-FiTConv numbers.
