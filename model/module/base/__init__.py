"""Shim — use ``model.backbone.rifter.base``."""

from model.backbone.rifter.base import ACRepConvBNAct, ConvBNAct, make_update_norm

__all__ = ["ACRepConvBNAct", "ConvBNAct", "make_update_norm"]
