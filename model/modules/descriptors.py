"""Spatial-frequency descriptor used by the thermal encoder stream."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialFrequencyGateDescriptor(nn.Module):
    """Lightweight coordinate and low-frequency DCT cue descriptor."""

    def __init__(self, out_channels: int = 4, freq_size: int = 8):
        super().__init__()
        self.out_channels = out_channels
        self.freq_size = freq_size
        self.proj = nn.Sequential(
            nn.Conv2d(6, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
        )

    @staticmethod
    def dct_basis(
        size: int, u: int, v: int, device: torch.device, dtype: torch.dtype
    ) -> torch.Tensor:
        idx = torch.arange(size, device=device, dtype=dtype)
        yy, xx = torch.meshgrid(idx, idx, indexing="ij")
        basis_y = torch.cos(math.pi * (yy + 0.5) * u / size)
        basis_x = torch.cos(math.pi * (xx + 0.5) * v / size)
        return basis_y * basis_x

    def low_frequency_maps(
        self, x: torch.Tensor, h: int, w: int
    ) -> list[torch.Tensor]:
        size = min(self.freq_size, h, w)
        pooled = F.adaptive_avg_pool2d(x, (size, size))
        coeffs = []
        for u, v in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            basis = self.dct_basis(size, u, v, x.device, x.dtype).view(
                1, 1, size, size
            )
            coeff = (pooled * basis).mean(dim=(2, 3), keepdim=True)
            coeffs.append(coeff.expand(-1, -1, h, w))
        return coeffs

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        diff = (source - target).abs()
        cue = torch.cat([source, target, diff], dim=1).mean(dim=1, keepdim=True)
        h, w = cue.shape[-2:]
        coord_h = cue.mean(dim=3, keepdim=True).expand(-1, -1, h, w)
        coord_w = cue.mean(dim=2, keepdim=True).expand(-1, -1, h, w)
        freq_maps = self.low_frequency_maps(cue, h, w)
        return self.proj(torch.cat([coord_h, coord_w] + freq_maps, dim=1))
