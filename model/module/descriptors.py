"""Shim � use ``model.backbone.trunk.descriptors``."""

from model.backbone.trunk.descriptors import (
    GradientDirectionPrior,
    SeamSuppressionGate,
    SpatialFrequencyGateDescriptor,
)

__all__ = [
    "SpatialFrequencyGateDescriptor",
    "GradientDirectionPrior",
    "SeamSuppressionGate",
]
