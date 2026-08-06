"""Shim — use ``model.backbone.trunk.topology``."""

from model.backbone.trunk.topology import ConnectivityDirectionPrior, ConnectivityPrior

__all__ = ["ConnectivityPrior", "ConnectivityDirectionPrior"]
