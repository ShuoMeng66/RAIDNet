"""DualStreamTrunk package — industrial RGB–IR segmentation trunk for RAID-Net."""

from model.backbone.trunk.builder import DUAL_STREAM_TRUNK_CALIBRATED, build_model
from model.backbone.trunk.tkm import LegacySampleConv, TopologicalKnotConv, make_tkm
from model.backbone.trunk.trunk import (
    DualStreamTrunk,
    ModalEvidenceRouter,
    build_backbone,
    make_dual_stream_trunk,
    make_dual_stream_trunk_calibrated,
)

__all__ = [
    "DualStreamTrunk",
    "ModalEvidenceRouter",
    "TopologicalKnotConv",
    "LegacySampleConv",
    "make_tkm",
    "DUAL_STREAM_TRUNK_CALIBRATED",
    "build_backbone",
    "build_model",
    "make_dual_stream_trunk",
    "make_dual_stream_trunk_calibrated",
]
