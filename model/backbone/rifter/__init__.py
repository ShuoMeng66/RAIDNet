"""Vendored RIFTER-Net AER backbone (cite RIFTER-Net; not a RAID-Net novelty claim).

RAID-Net builds on this backbone via ``model.raid`` (HIREG) + training recipe.
"""

from model.backbone.rifter.aer import (
    AERBlock,
    AERModel,
    build_backbone,
    make_budgeted_event_aer,
    make_budgeted_event_aer_calibrated,
)
from model.backbone.rifter.builder import RIFTER_BEAER_CALIBRATED, build_model

__all__ = [
    "AERBlock",
    "AERModel",
    "RIFTER_BEAER_CALIBRATED",
    "build_backbone",
    "build_model",
    "make_budgeted_event_aer",
    "make_budgeted_event_aer_calibrated",
]
