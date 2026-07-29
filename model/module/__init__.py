"""RAID-Net modules: HIREG front-end + AER evidence-routing backbone blocks."""

from .hireg import HybridIREnhanceGate, HIREG
from .fitconv import FiTConv2d
from .descriptors import (
    SpatialFrequencyGateDescriptor,
    GradientDirectionPrior,
    SeamSuppressionGate,
)
from .morphology import EvidencePreservingMorphologyUpdate
from .topology import TopologyEvidence, TopologyDirectionPrior

__all__ = [
    "HybridIREnhanceGate",
    "HIREG",
    "FiTConv2d",
    "SpatialFrequencyGateDescriptor",
    "GradientDirectionPrior",
    "SeamSuppressionGate",
    "EvidencePreservingMorphologyUpdate",
    "TopologyEvidence",
    "TopologyDirectionPrior",
]
