"""Shim — use ``model.backbone.rifter.descriptors``."""

from model.backbone.rifter.descriptors import (
    GradientDirectionPrior,
    SeamSuppressionGate,
    SpatialFrequencyGateDescriptor,
)

__all__ = [
    "SpatialFrequencyGateDescriptor",
    "GradientDirectionPrior",
    "SeamSuppressionGate",
]
