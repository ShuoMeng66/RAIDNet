"""Convolutional building blocks with structural re-parameterization."""

from __future__ import annotations

from typing import Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


class ACRepConvBNAct(nn.Module):
    """Asymmetric structural re-parameterized convolution block.

    Uses parallel ``3x3``, ``1x3``, and ``3x1`` Conv-BN branches during training
    and fuses them into a single ``3x3`` convolution when switched to deploy mode.
    """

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
        conv = branch[0]
        bn = branch[1]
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
        top = pad_h // 2
        bottom = pad_h - top
        left = pad_w // 2
        right = pad_w - left
        return F.pad(kernel, [left, right, top, bottom])

    def get_equivalent_kernel_bias(self) -> Tuple[torch.Tensor, torch.Tensor]:
        kernel_3x3, bias_3x3 = self.fuse_conv_bn(self.branch_3x3)
        kernel_1x3, bias_1x3 = self.fuse_conv_bn(self.branch_1x3)
        kernel_3x1, bias_3x1 = self.fuse_conv_bn(self.branch_3x1)
        kernel = (
            kernel_3x3 + self.pad_to_3x3(kernel_1x3) + self.pad_to_3x3(kernel_3x1)
        )
        bias = bias_3x3 + bias_1x3 + bias_3x1
        return kernel, bias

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
        del self.branch_3x3
        del self.branch_1x3
        del self.branch_3x1
        self.deploy = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deploy:
            return self.act(self.reparam(x))
        out = self.branch_3x3(x) + self.branch_1x3(x) + self.branch_3x1(x)
        return self.act(out)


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
        layers = [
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
