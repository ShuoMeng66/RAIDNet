"""Shim — use ``model.backbone.aer.descriptors``."""

from model.backbone.aer.descriptors import (
    GradientDirectionPrior,
    SeamSuppressionGate,
    SpatialFrequencyGateDescriptor,
)

__all__ = [
    "SpatialFrequencyGateDescriptor",
    "GradientDirectionPrior",
    "SeamSuppressionGate",
]
