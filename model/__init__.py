"""RAID-Net model package.

- ``model.raid``: HIREG frontend (RAID)
- ``model.backbone.trunk``: DualStreamTrunk + TopologicalKnotConv (TKM)
"""

from model.backbone.trunk.builder import build_model
from model.model import RAIDNet, build_raidnet

__all__ = ["RAIDNet", "build_raidnet", "build_model"]
