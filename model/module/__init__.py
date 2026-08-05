"""Legacy import path shims.

Prefer:
  - ``model.raid`` for HIREG / RAIDFrontend
  - ``model.backbone.rifter`` for the RIFTER AER backbone
"""

from model.backbone.rifter.descriptors import (
    GradientDirectionPrior,
    SeamSuppressionGate,
    SpatialFrequencyGateDescriptor,
)
from model.backbone.rifter.fitconv import FiTConv2d
from model.backbone.rifter.morphology import EvidencePreservingMorphologyUpdate
from model.backbone.rifter.topology import TopologyDirectionPrior, TopologyEvidence
from model.raid.hireg import HIREG, HybridIREnhanceGate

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
