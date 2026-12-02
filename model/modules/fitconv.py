"""Direction-aware Local Sampling Convolution (DLSC)."""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FiTConv2d(nn.Module):
    """Direction-aware Local Sampling Convolution (DLSC).

    Combines an input-adaptive mixture of four canonical 1-D directional
    sampling stencils (horizontal, vertical, and two diagonals) with learnable
    per-point 2-D offsets.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        num_points: int = 5,
        stride: int = 1,
        groups: int = 1,
        act: bool = True,
        direction_adaptive: bool = False,
    ):
        super().__init__()
        self.num_points = num_points
        self.stride = stride
        self.direction_adaptive = direction_adaptive
        self.learn_offsets = True
        self.offset = nn.Conv2d(
            in_channels,
            2 * num_points,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=True,
        )
        self.weight_proj = nn.Sequential(
            nn.Conv2d(
                in_channels * num_points,
                out_channels,
                kernel_size=1,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.GELU() if act else nn.Identity(),
        )
        self.orientation_gate = None
        if direction_adaptive:
            self.orientation_gate = nn.Conv2d(
                in_channels, 4, kernel_size=1, stride=stride, bias=True
            )
            nn.init.zeros_(self.orientation_gate.weight)
            nn.init.zeros_(self.orientation_gate.bias)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

        base = torch.linspace(
            -(num_points - 1) / 2.0, (num_points - 1) / 2.0, steps=num_points
        )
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

    def make_base_pattern(
        self,
        x: torch.Tensor,
        h_out: int,
        w_out: int,
        direction_prior: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
            weights = F.interpolate(
                weights, size=(h_out, w_out), mode="bilinear", align_corners=False
            )
        patterns = self.base_patterns.view(1, 4, 2, self.num_points, 1, 1)
        weights = weights.view(weights.shape[0], 4, 1, 1, h_out, w_out)
        return (weights * patterns).sum(dim=1)

    def forward(
        self, x: torch.Tensor, direction_prior: torch.Tensor | None = None
    ) -> torch.Tensor:
        b, _, h, w = x.shape
        if self.stride > 1:
            h_out = math.ceil(h / self.stride)
            w_out = math.ceil(w / self.stride)
        else:
            h_out, w_out = h, w

        if self.learn_offsets:
            offsets = self.offset(x).view(b, 2, self.num_points, h_out, w_out)
        else:
            offsets = x.new_zeros(b, 2, self.num_points, h_out, w_out)
        yy, xx = torch.meshgrid(
            torch.arange(h_out, device=x.device, dtype=x.dtype),
            torch.arange(w_out, device=x.device, dtype=x.dtype),
            indexing="ij",
        )
        if self.stride > 1:
            yy = yy * self.stride
            xx = xx * self.stride

        base_grid = torch.stack([xx, yy], dim=0).view(1, 2, 1, h_out, w_out)
        pattern = self.make_base_pattern(
            x, h_out, w_out, direction_prior=direction_prior
        )
        coords = base_grid + pattern + offsets

        sampled = []
        for point_idx in range(self.num_points):
            coord = coords[:, :, point_idx]
            grid_x = 2.0 * coord[:, 0] / max(w - 1, 1) - 1.0
            grid_y = 2.0 * coord[:, 1] / max(h - 1, 1) - 1.0
            grid = torch.stack([grid_x, grid_y], dim=-1)
            sampled.append(
                F.grid_sample(
                    x,
                    grid,
                    mode="bilinear",
                    padding_mode="border",
                    align_corners=True,
                )
            )
        return self.weight_proj(torch.cat(sampled, dim=1))
