"""Shim � use ``model.backbone.dis.descriptors``."""

from model .backbone .dis .descriptors import (
GradientDirectionPrior ,
ArtifactSuppressGate ,
SpectralCueDescriptor ,
)

__all__ =[
"SpectralCueDescriptor",
"GradientDirectionPrior",
"ArtifactSuppressGate",
]
