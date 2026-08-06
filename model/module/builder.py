"""Shim — use ``model.backbone.trunk.builder``."""

from model.backbone.trunk.builder import (
    DUAL_STREAM_TRUNK_CALIBRATED,
    build_model,
    make_dual_stream_trunk,
    make_dual_stream_trunk_calibrated,
)

__all__ = [
    "build_model",
    "make_dual_stream_trunk",
    "make_dual_stream_trunk_calibrated",
    "DUAL_STREAM_TRUNK_CALIBRATED",
]
