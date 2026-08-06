"""Shim — use ``model.backbone.trunk.tkm``."""

from model.backbone.trunk.tkm import LegacySampleConv, TopologicalKnotConv, make_tkm

__all__ = ["LegacySampleConv", "TopologicalKnotConv", "make_tkm"]
