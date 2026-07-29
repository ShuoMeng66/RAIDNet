#!/usr/bin/env bash
# Setup Python env for RAID-Net (Linux / WSL / Git Bash)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"

PYTHON="${PYTHON:-python3}"
VENV="${VENV:-.venv}"

if [[ ! -d "$VENV" ]]; then
  "$PYTHON" -m venv "$VENV"
fi

# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install -U pip
pip install -r requirements.txt

echo "OK: env ready. Activate with: source $VENV/bin/activate"
echo "Smoke: python train.py --config config/A1-hireg-curriculum.yaml --data data/config/crack900.yaml --smoke"
