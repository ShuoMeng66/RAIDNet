"""RAID-Net incremental modules (HIREG frontend + wrapper).

Backbone code is under ``model.backbone.rifter`` and should be cited as RIFTER-Net.
"""

from model.raid.frontend import RAIDFrontend
from model.raid.hireg import HIREG, HybridIREnhanceGate

__all__ = ["RAIDFrontend", "HybridIREnhanceGate", "HIREG"]
