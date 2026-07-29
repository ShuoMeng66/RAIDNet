#!/usr/bin/env python3
"""Verify RAID-Net data roots under data/config/*.yaml."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

_REPO = Path(__file__).resolve().parents[1]
_DATA_CFG = _REPO / "data" / "config"
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
_ALLOWED = {"crack900", "crack448", "pst900", "fmb"}


def count_images(folder: Path) -> int:
    if not folder.is_dir():
        return 0
    return sum(1 for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def _resolve_root(root: Path) -> Path:
    if root.is_absolute():
        return root
    return (_REPO / root).resolve()


def check_crack(root: Path) -> dict:
    out = {"root": str(root), "ok": False, "detail": {}}
    if not root.is_dir():
        out["error"] = "missing root"
        return out
    for split in ("train", "val"):
        cands = [
            (root / split / "1_RGB", root / split / "2_IR", root / split / "labels"),
            (root / "1_RGB" / split, root / "2_IR" / split, root / "labels" / split),
            (root / split / "images", root / split / "image", root / split / "labels"),
            (root / split / "rgb", root / split / "ir", root / split / "labels"),
        ]
        found = None
        for a, b, c in cands:
            na, nb, nc = count_images(a), count_images(b), count_images(c)
            if na and nb and nc:
                found = {"rgb": na, "ir": nb, "labels": nc}
                break
        out["detail"][split] = found or {"error": "no matched triple"}
    out["ok"] = all(isinstance(out["detail"].get(s), dict) and "rgb" in out["detail"][s] for s in ("train", "val"))
    return out


def check_rgbt(root: Path) -> dict:
    out = {"root": str(root), "ok": False, "detail": {}}
    if not root.is_dir():
        out["error"] = "missing root"
        return out
    for split in ("train", "test"):
        rgb = count_images(root / split / "rgb")
        ir = count_images(root / split / "thermal")
        lb = count_images(root / split / "labels")
        out["detail"][split] = {"rgb": rgb, "thermal": ir, "labels": lb}
    out["ok"] = all(
        out["detail"][s]["rgb"] > 0 and out["detail"][s]["thermal"] > 0 and out["detail"][s]["labels"] > 0
        for s in ("train", "test")
    )
    return out


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, default=_DATA_CFG)
    args = p.parse_args()

    report = {}
    for yml in sorted(args.data_dir.glob("*.yaml")):
        cfg = yaml.safe_load(yml.read_text(encoding="utf-8")) or {}
        name = str(cfg.get("name") or yml.stem).lower()
        if name not in _ALLOWED:
            continue
        root = _resolve_root(Path(cfg.get("path") or cfg.get("dataset", {}).get("root", "")))
        report[name] = check_crack(root) if name in {"crack900", "crack448", "crack"} else check_rgbt(root)
        status = "OK" if report[name].get("ok") else "MISSING"
        print(f"[{status}] {name}: {root}")

    for m in sorted(_ALLOWED - set(report)):
        print(f"[MISSING] {m}: no yaml")
        report[m] = {"ok": False, "error": "no yaml"}

    out = _REPO / "experiments" / "verify_data_layout.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Wrote {out}")
    return 0 if all(report.get(n, {}).get("ok") for n in _ALLOWED) else 1


if __name__ == "__main__":
    raise SystemExit(main())
