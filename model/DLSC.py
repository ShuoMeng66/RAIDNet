"""Direction-aware Local Sampling Convolution (DLSC) and encoder blocks."""

from __future__ import annotations

import math
from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class ACRepConvBNAct(nn.Module):
    """Asymmetric structural re-parameterized 3x3 convolution block."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        groups: int = 1,
        act: bool = True,
        deploy: bool = False,
    ):
        super().__init__()
        self.deploy = deploy
        self.groups = groups
        self.act = nn.GELU() if act else nn.Identity()

        if deploy:
            self.reparam = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=3,
                padding=1,
                groups=groups,
                bias=True,
            )
        else:
            self.branch_3x3 = self.make_branch(in_channels, out_channels, 3, 1, groups)
            self.branch_1x3 = self.make_branch(
                in_channels, out_channels, (1, 3), (0, 1), groups
            )
            self.branch_3x1 = self.make_branch(
                in_channels, out_channels, (3, 1), (1, 0), groups
            )

    @staticmethod
    def make_branch(
        in_channels: int,
        out_channels: int,
        kernel_size: Union[int, Tuple[int, int]],
        padding: Union[int, Tuple[int, int]],
        groups: int,
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        )

    @staticmethod
    def fuse_conv_bn(branch: nn.Sequential) -> Tuple[torch.Tensor, torch.Tensor]:
        conv, bn = branch[0], branch[1]
        weight = conv.weight
        bias = torch.zeros(weight.shape[0], device=weight.device, dtype=weight.dtype)
        std = torch.sqrt(bn.running_var + bn.eps)
        scale = (bn.weight / std).reshape(-1, 1, 1, 1)
        fused_weight = weight * scale
        fused_bias = bn.bias + (bias - bn.running_mean) * bn.weight / std
        return fused_weight, fused_bias

    @staticmethod
    def pad_to_3x3(kernel: torch.Tensor) -> torch.Tensor:
        if kernel.shape[-2:] == (3, 3):
            return kernel
        pad_h = 3 - kernel.shape[-2]
        pad_w = 3 - kernel.shape[-1]
        top, left = pad_h // 2, pad_w // 2
        return F.pad(kernel, [left, pad_w - left, top, pad_h - top])

    def get_equivalent_kernel_bias(self) -> Tuple[torch.Tensor, torch.Tensor]:
        k3, b3 = self.fuse_conv_bn(self.branch_3x3)
        k13, b13 = self.fuse_conv_bn(self.branch_1x3)
        k31, b31 = self.fuse_conv_bn(self.branch_3x1)
        return k3 + self.pad_to_3x3(k13) + self.pad_to_3x3(k31), b3 + b13 + b31

    def switch_to_deploy(self) -> None:
        if self.deploy:
            return
        kernel, bias = self.get_equivalent_kernel_bias()
        conv = self.branch_3x3[0]
        self.reparam = nn.Conv2d(
            conv.in_channels,
            conv.out_channels,
            kernel_size=3,
            padding=1,
            groups=self.groups,
            bias=True,
        )
        self.reparam.weight.data.copy_(kernel)
        self.reparam.bias.data.copy_(bias)
        del self.branch_3x3, self.branch_1x3, self.branch_3x1
        self.deploy = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.reparam(x))
        return self.act(self.branch_3x3(x) + self.branch_1x3(x) + self.branch_3x1(x))


class ConvBNAct(nn.Module):
    """Conv2d-BatchNorm2d-GELU block with optional 3x3 re-parameterization."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int = 3,
        groups: int = 1,
        act: bool = True,
        use_reparam: bool = False,
        deploy: bool = False,
    ):
        super().__init__()
        if use_reparam and kernel_size == 3:
            self.block = ACRepConvBNAct(
                in_channels, out_channels, groups=groups, act=act, deploy=deploy
            )
            return
        padding = kernel_size // 2
        layers: list[nn.Module] = [
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
        ]
        if act:
            layers.append(nn.GELU())
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SpatialFrequencyGateDescriptor(nn.Module):
    """Coordinate and low-frequency DCT cue descriptor for the thermal stream."""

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


class FiTConv2d(nn.Module):
    """Direction-aware Local Sampling Convolution (DLSC).

    Combines an input-conditioned mixture of four canonical directional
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


class RGBDetailFiTConvBlock(nn.Module):
    """Visible-stream encoder block with directional difference cues and DLSC."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        fit_conv_points: int = 5,
        use_reparam: bool = False,
        deploy_reparam: bool = False,
    ):
        super().__init__()
        self.stem = ConvBNAct(
            in_channels, out_channels, 3, use_reparam=use_reparam, deploy=deploy_reparam
        )
        self.diff_proj = nn.Sequential(
            ConvBNAct(out_channels * 4, out_channels, 1),
            ConvBNAct(
                out_channels,
                out_channels,
                3,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
        )
        self.refine = FiTConv2d(
            out_channels,
            out_channels,
            num_points=fit_conv_points,
            direction_adaptive=True,
        )
        self.scale = nn.Parameter(torch.tensor(0.5))

    @staticmethod
    def difference_cues(
        x: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        center = x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)
        h_diff = x - F.avg_pool2d(x, kernel_size=(1, 5), stride=1, padding=(0, 2))
        v_diff = x - F.avg_pool2d(x, kernel_size=(5, 1), stride=1, padding=(2, 0))
        return center, h_diff, v_diff

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)
        center, h_diff, v_diff = self.difference_cues(feat)
        cue = self.diff_proj(torch.cat([feat, center, h_diff, v_diff], dim=1))
        refined = self.refine(cue)
        return feat + torch.sigmoid(self.scale) * refined


class IRThermalFiTConvBlock(nn.Module):
    """Thermal-stream encoder block with multi-scale contrast, polarity, and DLSC."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        fit_conv_points: int = 5,
        use_reparam: bool = False,
        deploy_reparam: bool = False,
        freq_size: int = 8,
    ):
        super().__init__()
        self.stem = ConvBNAct(
            in_channels, out_channels, 3, use_reparam=use_reparam, deploy=deploy_reparam
        )
        self.contrast_proj = nn.Sequential(
            ConvBNAct(out_channels * 4, out_channels, 1),
            ConvBNAct(
                out_channels,
                out_channels,
                3,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
        )
        self.low_freq = SpatialFrequencyGateDescriptor(
            out_channels=4, freq_size=freq_size
        )
        self.gate = nn.Sequential(
            ConvBNAct(8, out_channels, 1),
            nn.Conv2d(out_channels, 1, kernel_size=1),
            nn.Sigmoid(),
        )
        self.refine = FiTConv2d(
            out_channels,
            out_channels,
            num_points=fit_conv_points,
            direction_adaptive=True,
        )
        self.scale = nn.Parameter(torch.tensor(0.5))

    @staticmethod
    def contrast(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
        return x - F.avg_pool2d(
            x, kernel_size=kernel_size, stride=1, padding=kernel_size // 2
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.stem(x)
        c3 = self.contrast(feat, 3)
        c5 = self.contrast(feat, 5)
        c7 = self.contrast(feat, 7)
        contrast_feat = self.contrast_proj(torch.cat([feat, c3, c5, c7], dim=1))

        thermal = feat.mean(dim=1, keepdim=True)
        hot = torch.relu(c3.mean(dim=1, keepdim=True))
        cold = torch.relu(-c3.mean(dim=1, keepdim=True))
        magnitude = c3.abs().mean(dim=1, keepdim=True)
        smooth = F.avg_pool2d(thermal, kernel_size=5, stride=1, padding=2)
        low = self.low_freq(feat, smooth.expand_as(feat))
        gate = self.gate(
            torch.cat([hot, cold, magnitude, thermal - smooth, low], dim=1)
        )

        refined = self.refine(contrast_feat)
        return feat + torch.sigmoid(self.scale) * gate * refined


class PlainEncoderBlock(nn.Module):
    """Standard convolutional encoder stage with optional DLSC refinement."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_fit_conv: bool = False,
        fit_conv_points: int = 5,
        directional_fit_conv: bool = False,
        use_reparam: bool = False,
        deploy_reparam: bool = False,
    ):
        super().__init__()
        refine = (
            FiTConv2d(
                out_channels,
                out_channels,
                num_points=fit_conv_points,
                direction_adaptive=directional_fit_conv,
            )
            if use_fit_conv
            else ConvBNAct(
                out_channels,
                out_channels,
                3,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            )
        )
        self.block = nn.Sequential(
            ConvBNAct(
                in_channels,
                out_channels,
                3,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
            refine,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def make_encoder_block(
    in_channels: int,
    out_channels: int,
    conv_type: str | None = "auto",
    use_fit_conv: bool = False,
    fit_conv_points: int = 5,
    directional_fit_conv: bool = False,
    use_reparam: bool = False,
    deploy_reparam: bool = False,
    gate_descriptor_freq_size: int = 8,
) -> nn.Module:
    if conv_type in (None, "auto"):
        conv_type = (
            "directional_fit_conv"
            if use_fit_conv and directional_fit_conv
            else "fit_conv"
            if use_fit_conv
            else "plain"
        )
    if conv_type in {"rgb_detail_fit_conv", "rgb_detail_stream"}:
        return RGBDetailFiTConvBlock(
            in_channels,
            out_channels,
            fit_conv_points=fit_conv_points,
            use_reparam=use_reparam,
            deploy_reparam=deploy_reparam,
        )
    if conv_type in {"ir_thermal_fit_conv", "ir_thermal_stream"}:
        return IRThermalFiTConvBlock(
            in_channels,
            out_channels,
            fit_conv_points=fit_conv_points,
            use_reparam=use_reparam,
            deploy_reparam=deploy_reparam,
            freq_size=gate_descriptor_freq_size,
        )
    if conv_type == "directional_fit_conv":
        return PlainEncoderBlock(
            in_channels,
            out_channels,
            use_fit_conv=True,
            fit_conv_points=fit_conv_points,
            directional_fit_conv=True,
            use_reparam=use_reparam,
            deploy_reparam=deploy_reparam,
        )
    if conv_type == "fit_conv":
        return PlainEncoderBlock(
            in_channels,
            out_channels,
            use_fit_conv=True,
            fit_conv_points=fit_conv_points,
            directional_fit_conv=False,
            use_reparam=use_reparam,
            deploy_reparam=deploy_reparam,
        )
    return PlainEncoderBlock(
        in_channels,
        out_channels,
        use_fit_conv=False,
        fit_conv_points=fit_conv_points,
        directional_fit_conv=False,
        use_reparam=use_reparam,
        deploy_reparam=deploy_reparam,
    )


DLSC = FiTConv2d
DLSCConv2d = FiTConv2d

__all__ = [
    "ACRepConvBNAct",
    "ConvBNAct",
    "SpatialFrequencyGateDescriptor",
    "FiTConv2d",
    "DLSC",
    "DLSCConv2d",
    "RGBDetailFiTConvBlock",
    "IRThermalFiTConvBlock",
    "PlainEncoderBlock",
    "make_encoder_block",
]
