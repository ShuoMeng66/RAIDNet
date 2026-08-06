"""Legacy shims — prefer ``model.raid`` / ``model.backbone.trunk``."""

from model.backbone.trunk.descriptors import (
    GradientDirectionPrior,
    SeamSuppressionGate,
    SpatialFrequencyGateDescriptor,
)
from model.backbone.trunk.morphology import EvidencePreservingMorphologyUpdate
from model.backbone.trunk.tkm import LegacySampleConv, TopologicalKnotConv, make_tkm
from model.backbone.trunk.topology import ConnectivityDirectionPrior, ConnectivityPrior
from model.raid.hireg import HIREG, HybridIREnhanceGate

__all__ = [
    "HybridIREnhanceGate",
    "HIREG",
    "LegacySampleConv",
    "TopologicalKnotConv",
    "make_tkm",
    "SpatialFrequencyGateDescriptor",
    "GradientDirectionPrior",
    "SeamSuppressionGate",
    "EvidencePreservingMorphologyUpdate",
    "ConnectivityPrior",
    "ConnectivityDirectionPrior",
]
