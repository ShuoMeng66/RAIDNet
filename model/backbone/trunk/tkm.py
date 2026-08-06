"""Encoder refine operators for the dual-stream trunk backbone.

- ``LegacySampleConv`` / ``LegacySampleConv``: legacy linear deformable sampling (A0 / old ckpts).
- ``TopologicalKnotConv``: RAID sewing block — topology gate + H/V depthwise knots + weave
  + residual. Motif inspired by asymmetric knot weaving with dynamic topology gating.

Use ``make_tkm(..., mode='legacy'|'sewn')`` at call sites.
"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class LegacySampleConv(nn.Module):
    """Legacy linear deformable conv with optional direction-adaptive patterns."""

    def __init__(
        self,
        in_channels,
        out_channels,
        num_points=5,
        stride=1,
        groups=1,
        act=True,
        direction_adaptive=False,
    ):
        super().__init__()
        self.num_points = num_points
        self.stride = stride
        self.direction_adaptive = direction_adaptive
        self.offset = nn.Conv2d(
            in_channels,
            2 * num_points,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=True,
        )
        self.weight_proj = nn.Sequential(
            nn.Conv2d(in_channels * num_points, out_channels, kernel_size=1, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU() if act else nn.Identity(),
        )
        self.orientation_gate = None
        if direction_adaptive:
            self.orientation_gate = nn.Conv2d(in_channels, 4, kernel_size=1, stride=stride, bias=True)
            nn.init.zeros_(self.orientation_gate.weight)
            nn.init.zeros_(self.orientation_gate.bias)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

        base = torch.linspace(-(num_points - 1) / 2.0, (num_points - 1) / 2.0, steps=num_points)
        diagonal = base / math.sqrt(2.0)
        patterns = torch.stack(
            [
                torch.stack([base, torch.zeros_like(base)], dim=0),
                torch.stack([torch.zeros_like(base), base], dim=0),
                torch.stack([diagonal, diagonal], dim=0),
                torch.stack([diagonal, -diagonal], dim=0),
            ],
            dim=0,
        )
        self.register_buffer("base_patterns", patterns)
        self.register_buffer("base_pattern", patterns[0])

    def make_base_pattern(self, x, h_out, w_out, direction_prior=None):
        if not self.direction_adaptive:
            return self.base_pattern.view(1, 2, self.num_points, 1, 1)
        logits = self.orientation_gate(x)
        if direction_prior is not None:
            if direction_prior.shape[-2:] != logits.shape[-2:]:
                direction_prior = F.interpolate(
                    direction_prior,
                    size=logits.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            logits = logits + direction_prior.to(dtype=logits.dtype)
        weights = torch.softmax(logits, dim=1)
        if weights.shape[-2:] != (h_out, w_out):
            weights = F.interpolate(weights, size=(h_out, w_out), mode="bilinear", align_corners=False)
        patterns = self.base_patterns.view(1, 4, 2, self.num_points, 1, 1)
        weights = weights.view(weights.shape[0], 4, 1, 1, h_out, w_out)
        return (weights * patterns).sum(dim=1)

    def forward(self, x, direction_prior=None):
        b, _, h, w = x.shape
        if self.stride > 1:
            h_out = math.ceil(h / self.stride)
            w_out = math.ceil(w / self.stride)
        else:
            h_out, w_out = h, w

        offsets = self.offset(x).view(b, 2, self.num_points, h_out, w_out)
        yy, xx = torch.meshgrid(
            torch.arange(h_out, device=x.device, dtype=x.dtype),
            torch.arange(w_out, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        if self.stride > 1:
            yy = yy * self.stride
            xx = xx * self.stride

        base_grid = torch.stack([xx, yy], dim=0).view(1, 2, 1, h_out, w_out)
        pattern = self.make_base_pattern(x, h_out, w_out, direction_prior=direction_prior)
        coords = base_grid + pattern + offsets

        sampled = []
        for point_idx in range(self.num_points):
            coord = coords[:, :, point_idx]
            grid_x = 2.0 * coord[:, 0] / max(w - 1, 1) - 1.0
            grid_y = 2.0 * coord[:, 1] / max(h - 1, 1) - 1.0
            grid = torch.stack([grid_x, grid_y], dim=-1)
            sampled.append(F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=True))
        return self.weight_proj(torch.cat(sampled, dim=1))


# Historical name for classic operator (A0 / checkpoint reeval)
LegacySampleConv = LegacySampleConv


def _knot_kernel(num_points: int) -> int:
    k = max(3, int(num_points) * 2 - 3)
    if k % 2 == 0:
        k += 1
    return k


class TopologicalKnotConv(nn.Module):
    """Topology-gated H/V knot weave (+ optional classic FiT refine).

    X → entry → t_mask (topo gate)
             → H-knot (1×k DW) ∥ V-knot (k×1 DW) → weave
             → residual + weave ⊗ t_mask
             → optional LegacySampleConv refine
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        num_points=5,
        stride=1,
        groups=1,
        act=True,
        direction_adaptive=False,
        mid_channels: Optional[int] = None,
        knot_kernel: Optional[int] = None,
        use_fit_refine: bool = True,
    ):
        super().__init__()
        del groups  # kept for API parity with LegacySampleConv
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.stride = int(stride)
        self.direction_adaptive = bool(direction_adaptive)
        mid = int(mid_channels) if mid_channels is not None else self.out_channels
        k = int(knot_kernel) if knot_kernel is not None else _knot_kernel(num_points)
        pad = (k - 1) // 2

        self.entry = nn.Sequential(
            nn.Conv2d(self.in_channels, mid, kernel_size=3, stride=self.stride, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True),
        )
        self.topology_gate = nn.Sequential(
            nn.Conv2d(mid, mid, kernel_size=1, bias=True),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.direction_adapt = None
        if self.direction_adaptive:
            self.direction_adapt = nn.Conv2d(mid, mid, kernel_size=1, bias=True)
            nn.init.zeros_(self.direction_adapt.weight)
            nn.init.zeros_(self.direction_adapt.bias)

        self.h_knot = nn.Conv2d(mid, mid, kernel_size=(1, k), padding=(0, pad), groups=mid, bias=False)
        self.v_knot = nn.Conv2d(mid, mid, kernel_size=(k, 1), padding=(pad, 0), groups=mid, bias=False)
        self.weave = nn.Sequential(
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True) if act else nn.Identity(),
            nn.Conv2d(mid, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(inplace=True) if act else nn.Identity(),
            nn.Conv2d(mid, mid, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
        )
        if mid != self.out_channels:
            self.exit = nn.Sequential(
                nn.Conv2d(mid, self.out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(self.out_channels),
                nn.SiLU(inplace=True) if act else nn.Identity(),
            )
        else:
            self.exit = nn.Identity()

        self.fit_refine = None
        if use_fit_refine:
            self.fit_refine = LegacySampleConv(
                self.out_channels,
                self.out_channels,
                num_points=num_points,
                stride=1,
                direction_adaptive=direction_adaptive,
            )

    def _topology_mask(self, feat: torch.Tensor, direction_prior: Optional[torch.Tensor]) -> torch.Tensor:
        logits = self.topology_gate[0](feat)
        logits = self.topology_gate[1](logits)
        logits = self.topology_gate[2](logits)
        if self.direction_adapt is not None:
            adapt = self.direction_adapt(feat)
            if direction_prior is not None:
                if direction_prior.shape[1] == 4:
                    prior = direction_prior.mean(dim=1, keepdim=True).expand(-1, feat.shape[1], -1, -1)
                elif direction_prior.shape[1] == 1:
                    prior = direction_prior.expand(-1, feat.shape[1], -1, -1)
                else:
                    prior = direction_prior
                if prior.shape[-2:] != adapt.shape[-2:]:
                    prior = F.interpolate(prior, size=adapt.shape[-2:], mode="bilinear", align_corners=False)
                if prior.shape[1] != adapt.shape[1]:
                    prior = prior.mean(dim=1, keepdim=True).expand(-1, adapt.shape[1], -1, -1)
                adapt = adapt + prior.to(dtype=adapt.dtype)
            logits = logits + adapt
        return torch.sigmoid(logits)

    def forward(self, x: torch.Tensor, direction_prior: Optional[torch.Tensor] = None) -> torch.Tensor:
        feat = self.entry(x)
        t_mask = self._topology_mask(feat, direction_prior)
        woven = self.weave(self.h_knot(feat) + self.v_knot(feat))
        out = self.exit(feat + woven * t_mask)
        if self.fit_refine is not None:
            out = out + self.fit_refine(out, direction_prior=direction_prior)
        return out


def make_tkm(
    in_channels: int,
    out_channels: int,
    *,
    mode: str = "knot",
    num_points: int = 5,
    direction_adaptive: bool = True,
    knot_kernel: Optional[int] = None,
    use_fit_refine: bool = True,
):
    mode = str(mode or "knot").lower()
    if mode in {"knot", "sew", "sewn", "tkm", "topology_knot"}:
        return TopologicalKnotConv(
            in_channels,
            out_channels,
            num_points=num_points,
            direction_adaptive=direction_adaptive,
            knot_kernel=knot_kernel,
            use_fit_refine=use_fit_refine,
        )
    return LegacySampleConv(
        in_channels,
        out_channels,
        num_points=num_points,
        direction_adaptive=direction_adaptive,
    )


__all__ = ["LegacySampleConv", "LegacySampleConv", "TopologicalKnotConv", "make_tkm"]
