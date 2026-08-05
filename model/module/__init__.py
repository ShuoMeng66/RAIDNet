"""Legacy import path shims. Prefer ``model.raid`` / ``model.backbone.aer``."""

from model.backbone.aer.descriptors import (
    GradientDirectionPrior,
    SeamSuppressionGate,
    SpatialFrequencyGateDescriptor,
)
from model.backbone.aer.fitconv import ClassicFiTConv2d, FiTConv2d, SewnFiTConv2d
from model.backbone.aer.morphology import EvidencePreservingMorphologyUpdate
from model.backbone.aer.topology import TopologyDirectionPrior, TopologyEvidence
from model.raid.hireg import HIREG, HybridIREnhanceGate

__all__ = [
    "HybridIREnhanceGate",
    "HIREG",
    "ClassicFiTConv2d",
    "FiTConv2d",
    "SewnFiTConv2d",
    "SpatialFrequencyGateDescriptor",
    "GradientDirectionPrior",
    "SeamSuppressionGate",
    "EvidencePreservingMorphologyUpdate",
    "TopologyEvidence",
    "TopologyDirectionPrior",
]
