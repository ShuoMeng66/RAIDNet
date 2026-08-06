"""RAID frontend package (HIREG) for industrial IR-dominant enhancement."""

from model.raid.frontend import RAIDFrontend
from model.raid.hireg import HIREG, HybridIREnhanceGate

__all__ = ["RAIDFrontend", "HybridIREnhanceGate", "HIREG"]
