"""Compatibility shims for model modules."""

from model .backbone .dis .descriptors import (
GradientDirectionPrior ,
ArtifactSuppressGate ,
SpectralCueDescriptor ,
)
from model .backbone .dis .morphology import ShapePreservingUpdate 
from model .backbone .dis .seamweave import SeamWeaveConv ,make_seamweave 
from model .backbone .dis .topology import ConnectivityDirectionPrior ,ConnectivityPrior 
__all__ =[
"SeamWeaveConv",
"make_seamweave",
"SpectralCueDescriptor",
"GradientDirectionPrior",
"ArtifactSuppressGate",
"ShapePreservingUpdate",
"ConnectivityPrior",
"ConnectivityDirectionPrior",
]
