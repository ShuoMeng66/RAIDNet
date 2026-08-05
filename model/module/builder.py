"""Shim — use ``model.backbone.aer.builder``."""

from model.backbone.aer.builder import (  # noqa: F401
    RAID_AER_CALIBRATED,
    RIFTER_BEAER_CALIBRATED,
    build_model,
    make_budgeted_event_aer,
    make_budgeted_event_aer_calibrated,
)

__all__ = [
    "build_model",
    "make_budgeted_event_aer",
    "make_budgeted_event_aer_calibrated",
    "RAID_AER_CALIBRATED",
    "RIFTER_BEAER_CALIBRATED",
]
