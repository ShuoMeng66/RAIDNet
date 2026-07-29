@echo off
REM Setup Python env for RAID-Net (Windows)
set ROOT=%~dp0..\..
cd /d "%ROOT%"
if not exist .venv (
  python -m venv .venv
)
call .venv\Scripts\activate.bat
python -m pip install -U pip
pip install -r requirements.txt
echo OK: env ready. Activate: .venv\Scripts\activate
echo Smoke: python train.py --config config/A1-hireg-curriculum.yaml --data data/config/crack900.yaml --smoke
