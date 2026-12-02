"""Core feature sampling and frequency-cue modules used by RAIDNet."""

from .descriptors import SpatialFrequencyGateDescriptor
from .fitconv import FiTConv2d

__all__ = [
    "FiTConv2d",
    "SpatialFrequencyGateDescriptor",
]
