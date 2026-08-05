#!/usr/bin/env python3
"""Run the 2×2 HIREG × curriculum ablation sequentially.

Examples:
  python scripts/run_ablation.py --data data/config/crack900.yaml --epochs 200 --device 0
  python scripts/run_ablation.py --data data/config/crack900.yaml --max-steps 50
  nohup python scripts/run_ablation.py --data data/config/crack900.yaml --epochs 200 --device 0 > ablation.log 2>&1 &
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]

# Order: baseline → curriculum → hireg → full (matches paper ablation narrative)
DEFAULT_CONFIGS = [
    "config/A0-baseline-no-hireg.yaml",
    "config/A0-curriculum.yaml",
    "config/A1-hireg.yaml",
    "config/A1-hireg-curriculum.yaml",
]


def main() -> int:
    p = argparse.ArgumentParser(description="Run RAID-Net ablation suite")
    p.add_argument("--data", type=Path, required=True, help="Dataset yaml under data/config/")
    p.add_argument(
        "--configs",
        nargs="+",
        default=DEFAULT_CONFIGS,
        help="Config paths relative to repo root (default: all 4 ablation YAMLs)",
    )
    p.add_argument("--max-steps", type=int, default=0, help="Forwarded to train.py (0 = full epochs)")
    p.add_argument("--epochs", type=int, default=None, help="Override train.epochs for every run (e.g. 200)")
    p.add_argument("--device", type=str, default=None, help="GPU id / device, e.g. 0 or cuda:0")
    p.add_argument("--smoke", action="store_true", help="Forwarded to train.py synthetic smoke")
    p.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Keep going if one run fails (default: stop on first failure)",
    )
    p.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter for train.py (default: current)",
    )
    args = p.parse_args()

    data = args.data if args.data.is_absolute() else (_REPO / args.data)
    if not data.is_file() and not args.smoke:
        print(f"ERROR: data yaml not found: {data}", file=sys.stderr)
        return 2

    results = []
    t0 = time.perf_counter()
    for i, cfg_rel in enumerate(args.configs, 1):
        cfg = Path(cfg_rel) if Path(cfg_rel).is_absolute() else (_REPO / cfg_rel)
        if not cfg.is_file():
            print(f"ERROR: config not found: {cfg}", file=sys.stderr)
            results.append((cfg_rel, "missing", 0.0))
            if not args.continue_on_error:
                return 2
            continue

        cmd = [args.python, str(_REPO / "train.py"), "--config", str(cfg), "--data", str(data)]
        if args.smoke:
            cmd.append("--smoke")
        if args.max_steps > 0:
            cmd.extend(["--max-steps", str(args.max_steps)])
        if args.epochs is not None:
            cmd.extend(["--epochs", str(args.epochs)])
        if args.device is not None:
            cmd.extend(["--device", str(args.device)])

        print("=" * 72, flush=True)
        print(f"[{i}/{len(args.configs)}] START {cfg.name}", flush=True)
        print(" ".join(cmd), flush=True)
        print("=" * 72, flush=True)

        t_run = time.perf_counter()
        proc = subprocess.run(cmd, cwd=str(_REPO))
        elapsed = time.perf_counter() - t_run
        status = "ok" if proc.returncode == 0 else f"fail({proc.returncode})"
        results.append((cfg.name, status, elapsed))
        print(f"[{i}/{len(args.configs)}] END {cfg.name} → {status} ({elapsed / 60:.1f} min)", flush=True)

        if proc.returncode != 0 and not args.continue_on_error:
            break

    total = time.perf_counter() - t0
    print("\n" + "=" * 72, flush=True)
    print("Ablation summary", flush=True)
    for name, status, elapsed in results:
        print(f"  {name:28s}  {status:10s}  {elapsed / 60:7.1f} min", flush=True)
    print(f"Total wall time: {total / 60:.1f} min", flush=True)
    print("=" * 72, flush=True)

    failed = [r for r in results if not str(r[1]).startswith("ok")]
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
