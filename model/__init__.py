"""RAID-Net model package.

- ``model.raid``: HIREG frontend (RAID novelty)
- ``model.backbone.aer``: dual-stream AER backbone + Sewn/Classic FiTConv
"""

from model.backbone.aer.builder import build_model
from model.model import RAIDNet, build_raidnet

__all__ = ["RAIDNet", "build_raidnet", "build_model"]
