"""RAID-Net incremental modules (HIREG frontend + wrapper).

Backbone code is under ``model.backbone.aer`` (cite prior AER work).
"""

from model.raid.frontend import RAIDFrontend
from model.raid.hireg import HIREG, HybridIREnhanceGate

__all__ = ["RAIDFrontend", "HybridIREnhanceGate", "HIREG"]
