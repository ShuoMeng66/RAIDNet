"""RAID-Net model package.

- ``model.raid``: HIREG frontend (RAID novelty)
- ``model.backbone.rifter``: vendored RIFTER-Net AER backbone (cite RIFTER-Net)
"""

from model.backbone.rifter.builder import build_model
from model.model import RAIDNet, build_raidnet

__all__ = ["RAIDNet", "build_raidnet", "build_model"]
