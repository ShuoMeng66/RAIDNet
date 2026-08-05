"""Dual-stream AER backbone package (``model.backbone.aer``)."""

from model.backbone.aer.aer import (
    AERBlock,
    AERModel,
    build_backbone,
    make_budgeted_event_aer,
    make_budgeted_event_aer_calibrated,
)
from model.backbone.aer.builder import RAID_AER_CALIBRATED, RIFTER_BEAER_CALIBRATED, build_model
from model.backbone.aer.fitconv import (
    ClassicFiTConv2d,
    FiTConv2d,
    SewnFiTConv2d,
    make_fit_refine,
)

__all__ = [
    "AERBlock",
    "AERModel",
    "ClassicFiTConv2d",
    "FiTConv2d",
    "SewnFiTConv2d",
    "make_fit_refine",
    "RAID_AER_CALIBRATED",
    "RIFTER_BEAER_CALIBRATED",
    "build_backbone",
    "build_model",
    "make_budgeted_event_aer",
    "make_budgeted_event_aer_calibrated",
]
