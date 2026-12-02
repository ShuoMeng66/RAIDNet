"""Dual-stream architecture and core modules of RAIDNet.

Implements the dual-stream encoder-decoder trunk together with:
- Direction-aware Local Sampling Convolution (DLSC) encoder blocks
- Selective Residual Allocation (SRA) cross-modal interaction modules
- Hierarchical Detail Refinement (HDR) inter-stage calibration blocks
- Conflict-guided Mask Fusion (CMF) prediction head
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.base import ACRepConvBNAct, ConvBNAct
from model.modules import FiTConv2d, SpatialFrequencyGateDescriptor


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
    if conv_type == "rgb_detail_fit_conv":
        return RGBDetailFiTConvBlock(
            in_channels,
            out_channels,
            fit_conv_points=fit_conv_points,
            use_reparam=use_reparam,
            deploy_reparam=deploy_reparam,
        )
    if conv_type == "ir_thermal_fit_conv":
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


class ConvBottleneck(nn.Module):
    """Residual convolutional bottleneck for a single modality stream."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        use_reparam: bool = False,
        deploy_reparam: bool = False,
    ):
        super().__init__()
        self.in_proj = ConvBNAct(in_channels, out_channels, 1)
        self.block = nn.Sequential(
            ConvBNAct(
                out_channels,
                out_channels,
                3,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
            ConvBNAct(
                out_channels,
                out_channels,
                3,
                act=False,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.in_proj(x)
        return self.act(self.block(x) + x)


class BilinearUpBlock(nn.Module):
    """Decoder stage with bilinear upsampling and skip concatenation."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        use_reparam: bool = False,
        deploy_reparam: bool = False,
    ):
        super().__init__()
        self.proj = ConvBNAct(in_channels, out_channels, 1)
        self.fuse = nn.Sequential(
            ConvBNAct(
                out_channels + skip_channels,
                out_channels,
                3,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
            ConvBNAct(
                out_channels,
                out_channels,
                3,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)
        x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(
                x, size=skip.shape[-2:], mode="bilinear", align_corners=False
            )
        return self.fuse(torch.cat([skip, x], dim=1))


class ResidualCalibrationGate(nn.Module):
    """Doubly-stochastic two-stream residual calibration gate via Sinkhorn."""

    def __init__(
        self,
        sinkhorn_iters: int = 4,
        identity_bias: float = 1.5,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.num_streams = 2
        self.sinkhorn_iters = int(sinkhorn_iters)
        self.eps = float(eps)

        logits = torch.zeros(2, 2)
        logits[0, 0] = float(identity_bias)
        logits[1, 1] = float(identity_bias)
        self.logits = nn.Parameter(logits)

    def sinkhorn_matrix(
        self, dtype: torch.dtype | None = None, device: torch.device | None = None
    ) -> torch.Tensor:
        logits = self.logits
        if device is not None:
            logits = logits.to(device=device)

        z = logits.float()
        p = torch.exp(z - z.max()).clamp_min(self.eps)

        for _ in range(max(1, self.sinkhorn_iters)):
            p = p / p.sum(dim=1, keepdim=True).clamp_min(self.eps)
            p = p / p.sum(dim=0, keepdim=True).clamp_min(self.eps)

        if dtype is not None:
            p = p.to(dtype=dtype)
        return p

    def forward(
        self,
        x: torch.Tensor,
        candidate: torch.Tensor,
        return_matrix: bool = False,
    ):
        if x.shape != candidate.shape:
            raise ValueError(
                "ResidualCalibrationGate requires x and candidate to have the same shape, "
                f"got {tuple(x.shape)} and {tuple(candidate.shape)}"
            )

        p = self.sinkhorn_matrix(dtype=x.dtype, device=x.device)
        alpha = p[0, 1]
        out = x + alpha * (candidate - x)

        if return_matrix:
            return out, p
        return out


class AERBlock(nn.Module):
    """Selective Residual Allocation (SRA) module for cross-modal interaction.

    Predicts pixelwise routing weights across detail-to-stable transfer,
    stable-to-detail transfer, and contamination suppression, then calibrates
    accepted boundary-residual updates with Sinkhorn-constrained gates.
    """

    def __init__(
        self,
        channels: int,
        level: int = 0,
        use_reparam: bool = False,
        deploy_reparam: bool = False,
        use_event_trigger: bool = False,
        trigger_threshold: float = 0.15,
        trigger_hard_inference: bool = True,
        trigger_block_size: int = 1,
        use_residual_calibration: bool = False,
        residual_calibration_iters: int = 4,
        residual_calibration_identity_bias: float = 1.5,
        residual_calibration_eps: float = 1e-6,
        force_no_suppress: bool = False,
        sra_direction_mode: str = "adaptive",
    ):
        super().__init__()
        self.level = int(level)
        self.use_event_trigger = use_event_trigger
        self.trigger_threshold = float(trigger_threshold)
        self.trigger_hard_inference = trigger_hard_inference
        self.trigger_block_size = max(1, int(trigger_block_size))
        self.use_residual_calibration = bool(use_residual_calibration)
        self.force_no_suppress = bool(force_no_suppress)
        self.sra_direction_mode = str(sra_direction_mode)
        if self.sra_direction_mode not in {"adaptive", "equal"}:
            raise ValueError("sra_direction_mode must be adaptive or equal")

        cue_channels = channels * 4 + 3
        self.direction_head = nn.Sequential(
            ConvBNAct(
                cue_channels,
                channels,
                3,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
            nn.Conv2d(channels, 3, 1),
        )
        self.channel_gate = nn.Sequential(
            ConvBNAct(
                cue_channels,
                channels,
                3,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
            nn.Conv2d(channels, channels * 2, 1),
            nn.Sigmoid(),
        )
        self.detail_update = nn.Sequential(
            ConvBNAct(
                channels, channels, 3, use_reparam=use_reparam, deploy=deploy_reparam
            ),
            ConvBNAct(
                channels, channels, 3, use_reparam=use_reparam, deploy=deploy_reparam
            ),
        )
        self.stable_update = nn.Sequential(
            ConvBNAct(
                channels, channels, 3, use_reparam=use_reparam, deploy=deploy_reparam
            ),
            ConvBNAct(
                channels, channels, 3, use_reparam=use_reparam, deploy=deploy_reparam
            ),
        )
        self.scale = nn.Parameter(torch.tensor(-2.0))

        if self.use_residual_calibration:
            self.dsrc_detail = ResidualCalibrationGate(
                sinkhorn_iters=residual_calibration_iters,
                identity_bias=residual_calibration_identity_bias,
                eps=residual_calibration_eps,
            )
            self.dsrc_stable = ResidualCalibrationGate(
                sinkhorn_iters=residual_calibration_iters,
                identity_bias=residual_calibration_identity_bias,
                eps=residual_calibration_eps,
            )
        else:
            self.dsrc_detail = None
            self.dsrc_stable = None

    @staticmethod
    def boundary_residual(x: torch.Tensor) -> torch.Tensor:
        return x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)

    @staticmethod
    def normalize_hint(x: torch.Tensor) -> torch.Tensor:
        scale = x.detach().mean(dim=(2, 3), keepdim=True).clamp_min(1e-6)
        return x / scale

    @staticmethod
    def scalar_map(value: float, like: torch.Tensor) -> torch.Tensor:
        return torch.as_tensor(value, dtype=like.dtype, device=like.device)

    def block_trigger(self, trigger: torch.Tensor) -> torch.Tensor:
        if self.trigger_block_size <= 1:
            return trigger
        block = self.trigger_block_size
        pooled = F.avg_pool2d(trigger, kernel_size=block, stride=block, ceil_mode=True)
        if not self.training and self.trigger_hard_inference:
            pooled = (pooled >= self.trigger_threshold).to(trigger.dtype)
        return F.interpolate(pooled, size=trigger.shape[-2:], mode="nearest")

    def forward(
        self,
        detail_feat: torch.Tensor,
        stable_feat: torch.Tensor,
        return_maps: bool = False,
    ):
        detail_residual = self.boundary_residual(detail_feat)
        stable_residual = self.boundary_residual(stable_feat)
        detail_edge = self.normalize_hint(
            detail_residual.abs().mean(dim=1, keepdim=True)
        )
        stable_edge = self.normalize_hint(
            stable_residual.abs().mean(dim=1, keepdim=True)
        )
        conflict = self.normalize_hint(
            (detail_feat - stable_feat).abs().mean(dim=1, keepdim=True)
        )
        zero_hint = self.scalar_map(0.0, detail_edge).expand_as(detail_edge)

        cues = torch.cat(
            [
                detail_feat,
                stable_feat,
                detail_residual,
                stable_residual,
                detail_edge,
                stable_edge,
                conflict,
            ],
            dim=1,
        )
        direction_logits = self.direction_head(cues)
        direction = torch.softmax(direction_logits, dim=1)
        d2s_weight = direction[:, 0:1]
        s2d_weight = direction[:, 1:2]
        suppress_weight = direction[:, 2:3]

        if self.force_no_suppress:
            writes = torch.softmax(direction_logits[:, :2], dim=1)
            d2s_weight, s2d_weight = writes[:, :1], writes[:, 1:2]
            suppress_weight = torch.zeros_like(suppress_weight)
        if self.sra_direction_mode == "equal":
            d2s_weight = (1.0 - suppress_weight) * 0.5
            s2d_weight = d2s_weight

        transfer_weight = d2s_weight + s2d_weight
        trigger_source = torch.clamp(
            (detail_edge + stable_edge + conflict + zero_hint) / 4.0, 0.0, 1.0
        )
        trigger = transfer_weight * trigger_source
        raw_d2s_weight = d2s_weight.detach()
        raw_s2d_weight = s2d_weight.detach()
        raw_suppress_weight = suppress_weight.detach()

        if self.use_event_trigger:
            trigger = self.block_trigger(trigger)
            trigger_rate = trigger.mean()
            hard_skip = (
                (not self.training)
                and self.trigger_hard_inference
                and float(trigger_rate.detach().cpu()) < self.trigger_threshold
            )
            if hard_skip:
                if return_maps:
                    stats = {
                        "raw_detail_to_stable": raw_d2s_weight,
                        "raw_stable_to_detail": raw_s2d_weight,
                        "raw_suppress": raw_suppress_weight,
                        "detail_to_stable": d2s_weight.detach() * 0.0,
                        "stable_to_detail": s2d_weight.detach() * 0.0,
                        "suppress": torch.ones_like(suppress_weight),
                        "trigger": trigger.detach(),
                        "trigger_rate": trigger_rate.detach(),
                        "detail_to_stable_rate": self.scalar_map(0.0, trigger),
                        "stable_to_detail_rate": self.scalar_map(0.0, trigger),
                        "suppress_rate": self.scalar_map(1.0, trigger),
                        "hard_skip": self.scalar_map(1.0, trigger),
                        "residual_calibration_enabled": self.scalar_map(0.0, trigger),
                        "detail_edge": detail_edge,
                        "stable_edge": stable_edge,
                        "conflict": conflict,
                    }
                    return detail_feat, stable_feat, stats
                return detail_feat, stable_feat
            d2s_weight = d2s_weight * trigger
            s2d_weight = s2d_weight * trigger
        else:
            trigger_rate = transfer_weight.mean()

        gates = self.channel_gate(cues)
        d2s_gate, s2d_gate = gates.chunk(2, dim=1)
        scale = torch.sigmoid(self.scale)
        stable_source = self.detail_update(detail_residual)
        detail_source = self.stable_update(stable_residual)
        stable_update = scale * d2s_weight * d2s_gate * stable_source
        detail_update = scale * s2d_weight * s2d_gate * detail_source

        stable_candidate = stable_feat + stable_update
        detail_candidate = detail_feat + detail_update

        if self.use_residual_calibration:
            stable_out, stable_dsrc_matrix = self.dsrc_stable(
                stable_feat,
                stable_candidate,
                return_matrix=True,
            )
            detail_out, detail_dsrc_matrix = self.dsrc_detail(
                detail_feat,
                detail_candidate,
                return_matrix=True,
            )
        else:
            stable_out = stable_candidate
            detail_out = detail_candidate
            stable_dsrc_matrix = None
            detail_dsrc_matrix = None

        if return_maps:
            stats = {
                "raw_detail_to_stable": raw_d2s_weight,
                "raw_stable_to_detail": raw_s2d_weight,
                "raw_suppress": raw_suppress_weight,
                "detail_to_stable": d2s_weight,
                "stable_to_detail": s2d_weight,
                "suppress": suppress_weight,
                "trigger": trigger,
                "trigger_rate": trigger_rate,
                "detail_to_stable_rate": d2s_weight.mean(),
                "stable_to_detail_rate": s2d_weight.mean(),
                "suppress_rate": suppress_weight.mean(),
                "hard_skip": self.scalar_map(0.0, trigger),
                "residual_calibration_enabled": self.scalar_map(
                    1.0 if self.use_residual_calibration else 0.0, trigger
                ),
                "detail_edge": detail_edge,
                "stable_edge": stable_edge,
                "conflict": conflict,
            }
            if self.use_residual_calibration:
                stats.update(
                    {
                        "residual_calibration_detail_identity": detail_dsrc_matrix[
                            0, 0
                        ].detach(),
                        "residual_calibration_detail_candidate": detail_dsrc_matrix[
                            0, 1
                        ].detach(),
                        "residual_calibration_stable_identity": stable_dsrc_matrix[
                            0, 0
                        ].detach(),
                        "residual_calibration_stable_candidate": stable_dsrc_matrix[
                            0, 1
                        ].detach(),
                    }
                )
            return detail_out, stable_out, stats
        return detail_out, stable_out


class ProbabilityConflictCue(nn.Module):
    """Information-geometric discrepancy cues on branch mask probabilities."""

    def __init__(self, local_kernel: int = 5, eps: float = 1e-6):
        super().__init__()
        self.local_kernel = int(local_kernel)
        self.eps = float(eps)

    def safe_prob(self, prob: torch.Tensor) -> torch.Tensor:
        return prob.clamp(self.eps, 1.0 - self.eps)

    def kl_bernoulli(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        p = self.safe_prob(p)
        q = self.safe_prob(q)
        return p * (torch.log(p) - torch.log(q)) + (1.0 - p) * (
            torch.log(1.0 - p) - torch.log(1.0 - q)
        )

    def bernoulli_info_geometry(
        self, detail_prob: torch.Tensor, stable_prob: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = self.safe_prob(detail_prob)
        q = self.safe_prob(stable_prob)
        m = self.safe_prob(0.5 * (p + q))
        js_div = 0.5 * self.kl_bernoulli(p, m) + 0.5 * self.kl_bernoulli(q, m)
        js_div = js_div.clamp_min(0.0)
        affinity = torch.sqrt((p * q).clamp_min(self.eps)) + torch.sqrt(
            ((1.0 - p) * (1.0 - q)).clamp_min(self.eps)
        )
        hellinger_sq = (1.0 - affinity).clamp_min(0.0)
        hellinger = torch.sqrt(hellinger_sq + self.eps) - math.sqrt(self.eps)
        return js_div, hellinger

    @staticmethod
    def binary_boundary(prob: torch.Tensor) -> torch.Tensor:
        dilated = F.max_pool2d(prob, kernel_size=3, stride=1, padding=1)
        eroded = -F.max_pool2d(-prob, kernel_size=3, stride=1, padding=1)
        return (dilated - eroded).clamp(0.0, 1.0)

    def normalize_map(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.detach().mean(dim=(2, 3), keepdim=True).clamp_min(self.eps)
        return x / scale

    def local_distribution(self, prob: torch.Tensor) -> torch.Tensor:
        kernel = max(1, self.local_kernel)
        if kernel % 2 == 0:
            kernel += 1
        padding = kernel // 2
        return F.avg_pool2d(prob, kernel_size=kernel, stride=1, padding=padding)

    def forward(
        self,
        detail_logits: torch.Tensor,
        stable_logits: torch.Tensor,
        size: tuple[int, int],
    ) -> torch.Tensor:
        detail_prob = torch.sigmoid(detail_logits)
        stable_prob = torch.sigmoid(stable_logits)
        if detail_prob.shape[-2:] != size:
            detail_prob = F.interpolate(
                detail_prob, size=size, mode="bilinear", align_corners=False
            )
        if stable_prob.shape[-2:] != size:
            stable_prob = F.interpolate(
                stable_prob, size=size, mode="bilinear", align_corners=False
            )

        detail_local = self.local_distribution(detail_prob)
        stable_local = self.local_distribution(stable_prob)
        js_div, hellinger = self.bernoulli_info_geometry(detail_local, stable_local)
        boundary_disagreement = (
            self.binary_boundary(detail_prob) - self.binary_boundary(stable_prob)
        ).abs()
        return torch.cat(
            [
                self.normalize_map(js_div),
                self.normalize_map(hellinger),
                self.normalize_map(boundary_disagreement),
            ],
            dim=1,
        )


class LightContextPyramid(nn.Module):
    """Multi-scale average-pooling context pyramid used in the fusion head."""

    def __init__(
        self, channels: int, use_reparam: bool = False, deploy_reparam: bool = False
    ):
        super().__init__()
        self.out = ConvBNAct(
            channels * 4, channels, 1, use_reparam=use_reparam, deploy=deploy_reparam
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.out(
            torch.cat(
                [
                    x,
                    F.avg_pool2d(x, kernel_size=3, stride=1, padding=1),
                    F.avg_pool2d(x, kernel_size=5, stride=1, padding=2),
                    F.avg_pool2d(x, kernel_size=7, stride=1, padding=3),
                ],
                dim=1,
            )
        )


class FeatureFusionHead(nn.Module):
    """Final dual-stream decoder feature fusion block."""

    def __init__(
        self,
        channels: int,
        out_channels: int = 1,
        extra_channels: int = 0,
        use_reparam: bool = False,
        deploy_reparam: bool = False,
    ):
        super().__init__()
        self.extra_channels = max(0, int(extra_channels))
        in_channels = channels * 2 + self.extra_channels
        gate_channels = channels * 3 + self.extra_channels
        self.mix = ConvBNAct(
            in_channels, channels, 1, use_reparam=use_reparam, deploy=deploy_reparam
        )
        self.context = LightContextPyramid(
            channels, use_reparam=use_reparam, deploy_reparam=deploy_reparam
        )
        self.modality_gate = nn.Sequential(
            ConvBNAct(
                gate_channels,
                channels,
                1,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
            nn.Conv2d(channels, 2, 1),
        )
        self.refine = nn.Sequential(
            ConvBNAct(
                channels * 2,
                channels,
                3,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
            ConvBNAct(
                channels, channels, 3, use_reparam=use_reparam, deploy=deploy_reparam
            ),
            nn.Conv2d(channels, out_channels, 1),
        )

    def forward(
        self,
        detail_feat: torch.Tensor,
        stable_feat: torch.Tensor,
        extra_cues: torch.Tensor | None = None,
    ) -> torch.Tensor:
        features = [detail_feat, stable_feat]
        gate_features = [detail_feat, stable_feat, (detail_feat - stable_feat).abs()]
        if self.extra_channels > 0:
            if extra_cues is None:
                raise ValueError(
                    "FeatureFusionHead with extra_channels > 0 requires extra cues."
                )
            features.append(extra_cues)
            gate_features.append(extra_cues)

        mixed = self.mix(torch.cat(features, dim=1))
        context = self.context(mixed)
        weights = torch.softmax(
            self.modality_gate(torch.cat(gate_features, dim=1)), dim=1
        )
        attended = weights[:, 0:1] * detail_feat + weights[:, 1:2] * stable_feat
        return self.refine(torch.cat([attended, context], dim=1))


class ConflictGuidedFusionHead(nn.Module):
    """Conflict-guided Mask Fusion (CMF) head."""

    def __init__(
        self,
        channels: int,
        out_channels: int = 1,
        cue_channels: int = 8,
        cue_weight: float = 1.0,
        local_kernel: int = 5,
        use_reparam: bool = False,
        deploy_reparam: bool = False,
    ):
        super().__init__()
        self.cue_weight = float(cue_weight)
        self.cue = ProbabilityConflictCue(local_kernel=local_kernel)
        self.cue_proj = ConvBNAct(
            3, cue_channels, 1, use_reparam=use_reparam, deploy=deploy_reparam
        )
        self.fusion = FeatureFusionHead(
            channels,
            out_channels,
            extra_channels=cue_channels,
            use_reparam=use_reparam,
            deploy_reparam=deploy_reparam,
        )

    def make_cues(
        self,
        detail_logits: torch.Tensor,
        stable_logits: torch.Tensor,
        size: tuple[int, int],
    ) -> torch.Tensor:
        cues = self.cue(detail_logits, stable_logits, size)
        return self.cue_proj(cues) * self.cue_weight

    def forward_with_cues(
        self,
        detail_feat: torch.Tensor,
        stable_feat: torch.Tensor,
        detail_logits: torch.Tensor,
        stable_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cues = self.make_cues(detail_logits, stable_logits, detail_feat.shape[-2:])
        logits = self.fusion(detail_feat, stable_feat, cues)
        return logits, cues

    def forward(
        self,
        detail_feat: torch.Tensor,
        stable_feat: torch.Tensor,
        detail_logits: torch.Tensor | None = None,
        stable_logits: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if detail_logits is None or stable_logits is None:
            raise ValueError(
                "ConflictGuidedFusionHead requires detail_logits and stable_logits."
            )
        cues = self.make_cues(detail_logits, stable_logits, detail_feat.shape[-2:])
        return self.fusion(detail_feat, stable_feat, cues)


FusionHead = FeatureFusionHead


class CrackLayerRefineBlock(nn.Module):
    """Hierarchical Detail Refinement (HDR) module between decoder stages."""

    def __init__(
        self,
        high_channels: int,
        low_channels: int,
        mid_ratio: float = 0.5,
        scale_init: float = -3.0,
        gate_bias: float = -1.0,
        detail_gate_weight: float = 1.0,
        stable_gate_weight: float = 1.0,
        mode: str = "semantic_gap",
        gap_weight: float = 0.6,
        semantic_detach: bool = True,
        straight_suppress_weight: float = 0.35,
        max_scale: float | None = None,
        use_reparam: bool = False,
        deploy_reparam: bool = False,
        line_kernel_size: int = 5,
        eps: float = 1e-6,
    ):
        super().__init__()
        self.eps = float(eps)
        self.detail_gate_weight = float(detail_gate_weight)
        self.stable_gate_weight = float(stable_gate_weight)
        self.mode = str(mode or "legacy").lower()
        if self.mode not in {"legacy", "semantic_gap"}:
            raise ValueError(f"Unsupported crack layer refinement mode '{self.mode}'.")
        self.gap_weight = float(gap_weight)
        self.semantic_detach = bool(semantic_detach)
        self.straight_suppress_weight = float(straight_suppress_weight)
        self.max_scale = None if max_scale is None else float(max_scale)
        mid_channels = max(8, int(round(float(low_channels) * float(mid_ratio))))
        line_kernel_size = max(3, int(line_kernel_size))
        if line_kernel_size % 2 == 0:
            line_kernel_size += 1
        center = line_kernel_size // 2
        kernels = torch.zeros(4, 1, line_kernel_size, line_kernel_size)
        kernels[0, 0, center, :] = 1.0
        kernels[1, 0, :, center] = 1.0
        for idx in range(line_kernel_size):
            kernels[2, 0, idx, idx] = 1.0
            kernels[3, 0, idx, line_kernel_size - 1 - idx] = 1.0
        kernels = kernels / kernels.sum(dim=(2, 3), keepdim=True).clamp_min(self.eps)
        self.register_buffer("line_kernels", kernels)

        self.detail_high = ConvBNAct(
            high_channels,
            low_channels,
            1,
            use_reparam=use_reparam,
            deploy=deploy_reparam,
        )
        self.stable_high = ConvBNAct(
            high_channels,
            low_channels,
            1,
            use_reparam=use_reparam,
            deploy=deploy_reparam,
        )
        cue_channels = 4 if self.mode == "legacy" else 8
        branch_in = low_channels * 2 + cue_channels
        self.detail_candidate = nn.Sequential(
            ConvBNAct(
                branch_in,
                mid_channels,
                1,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
            ConvBNAct(
                mid_channels,
                low_channels,
                3,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
            nn.Conv2d(low_channels, low_channels, 1),
        )
        self.stable_candidate = nn.Sequential(
            ConvBNAct(
                branch_in,
                mid_channels,
                1,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
            ConvBNAct(
                mid_channels,
                low_channels,
                3,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
            nn.Conv2d(low_channels, low_channels, 1),
        )
        self.spatial_gate = nn.Sequential(
            ConvBNAct(
                cue_channels,
                mid_channels,
                1,
                use_reparam=use_reparam,
                deploy=deploy_reparam,
            ),
            nn.Conv2d(mid_channels, 2, 1),
        )
        self.detail_channel_gate = self.make_channel_gate(
            branch_in, low_channels, mid_channels
        )
        self.stable_channel_gate = self.make_channel_gate(
            branch_in, low_channels, mid_channels
        )
        if self.mode == "semantic_gap":
            self.semantic_prior = nn.Sequential(
                ConvBNAct(
                    low_channels * 3,
                    mid_channels,
                    1,
                    use_reparam=use_reparam,
                    deploy=deploy_reparam,
                ),
                ConvBNAct(
                    mid_channels,
                    mid_channels,
                    3,
                    use_reparam=use_reparam,
                    deploy=deploy_reparam,
                ),
                nn.Conv2d(mid_channels, 1, 1),
            )
            nn.init.zeros_(self.semantic_prior[-1].weight)
            nn.init.zeros_(self.semantic_prior[-1].bias)
        else:
            self.semantic_prior = None
        self.scale = nn.Parameter(torch.tensor(float(scale_init)))
        nn.init.zeros_(self.spatial_gate[-1].weight)
        nn.init.constant_(self.spatial_gate[-1].bias, float(gate_bias))

    @staticmethod
    def make_channel_gate(
        in_channels: int, out_channels: int, mid_channels: int
    ) -> nn.Sequential:
        return nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, mid_channels, 1),
            nn.GELU(),
            nn.Conv2d(mid_channels, out_channels, 1),
            nn.Sigmoid(),
        )

    @staticmethod
    def boundary_residual(x: torch.Tensor) -> torch.Tensor:
        return x - F.avg_pool2d(x, kernel_size=3, stride=1, padding=1)

    def normalize_map(self, x: torch.Tensor) -> torch.Tensor:
        scale = x.detach().mean(dim=(2, 3), keepdim=True).clamp_min(self.eps)
        return (x / scale).clamp(0.0, 3.0) / 3.0

    def edge_map(self, x: torch.Tensor) -> torch.Tensor:
        return self.normalize_map(
            self.boundary_residual(x).abs().mean(dim=1, keepdim=True)
        )

    def line_map(self, x: torch.Tensor) -> torch.Tensor:
        responses = F.conv2d(
            x,
            self.line_kernels.to(dtype=x.dtype),
            padding=self.line_kernels.shape[-1] // 2,
        )
        return responses.amax(dim=1, keepdim=True).clamp(0.0, 1.0)

    def straight_map(self, x: torch.Tensor) -> torch.Tensor:
        responses = F.conv2d(
            x,
            self.line_kernels.to(dtype=x.dtype),
            padding=self.line_kernels.shape[-1] // 2,
        )
        return responses[:, 0:2].amax(dim=1, keepdim=True).clamp(0.0, 1.0)

    def make_low_cues(
        self, low_detail: torch.Tensor, low_stable: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        detail_edge = self.edge_map(low_detail)
        stable_edge = self.edge_map(low_stable)
        modal_diff = self.normalize_map(
            (low_detail - low_stable).abs().mean(dim=1, keepdim=True)
        )
        line = self.line_map(torch.maximum(detail_edge, stable_edge))
        crack_cue = torch.maximum(line, 0.5 * (detail_edge + stable_edge)).clamp(
            0.0, 1.0
        )
        return detail_edge, stable_edge, modal_diff, crack_cue

    def make_legacy_cues(
        self, low_detail: torch.Tensor, low_stable: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        detail_edge, stable_edge, modal_diff, crack_cue = self.make_low_cues(
            low_detail, low_stable
        )
        return (
            torch.cat([detail_edge, stable_edge, modal_diff, crack_cue], dim=1),
            crack_cue,
        )

    def semantic_map(
        self, detail_context: torch.Tensor, stable_context: torch.Tensor
    ) -> torch.Tensor:
        if self.semantic_prior is None:
            raise RuntimeError("semantic_map called when semantic prior is disabled.")
        x = torch.cat(
            [detail_context, stable_context, (detail_context - stable_context).abs()],
            dim=1,
        )
        return torch.sigmoid(self.semantic_prior(x))

    def make_semantic_gap_cues(
        self,
        low_detail: torch.Tensor,
        low_stable: torch.Tensor,
        semantic_prob: torch.Tensor,
    ):
        detail_edge, stable_edge, modal_diff, low_crack_cue = self.make_low_cues(
            low_detail, low_stable
        )
        edge_union = torch.maximum(detail_edge, stable_edge)
        straight_suppress = self.straight_map(edge_union)
        near_crack = F.max_pool2d(low_crack_cue, kernel_size=5, stride=1, padding=2)
        gap_cue = (semantic_prob * (1.0 - low_crack_cue) * near_crack).clamp(0.0, 1.0)
        cues = torch.cat(
            [
                detail_edge,
                stable_edge,
                modal_diff,
                low_crack_cue,
                semantic_prob,
                gap_cue,
                near_crack,
                straight_suppress,
            ],
            dim=1,
        )
        return cues, low_crack_cue, gap_cue, near_crack, straight_suppress

    def effective_scale(self) -> torch.Tensor:
        scale = torch.sigmoid(self.scale)
        if self.max_scale is not None and self.max_scale > 0:
            scale = scale.clamp(max=self.max_scale)
        return scale

    def forward(
        self,
        high_detail: torch.Tensor,
        high_stable: torch.Tensor,
        low_detail: torch.Tensor,
        low_stable: torch.Tensor,
        return_maps: bool = False,
    ):
        size = low_detail.shape[-2:]
        detail_context = self.detail_high(
            F.interpolate(high_detail, size=size, mode="bilinear", align_corners=False)
        )
        stable_context = self.stable_high(
            F.interpolate(high_stable, size=size, mode="bilinear", align_corners=False)
        )
        semantic_prob = None
        gap_cue = None
        low_crack_cue = None
        straight_suppress = None

        if self.mode == "legacy":
            cues, crack_cue = self.make_legacy_cues(low_detail, low_stable)
            gate_logits = self.spatial_gate(cues)
            detail_spatial = torch.sigmoid(gate_logits[:, 0:1]) * crack_cue
            stable_spatial = torch.sigmoid(gate_logits[:, 1:2]) * crack_cue
        else:
            semantic_prob = self.semantic_map(detail_context, stable_context)
            cues, low_crack_cue, gap_cue, _near_crack, straight_suppress = (
                self.make_semantic_gap_cues(
                    low_detail,
                    low_stable,
                    semantic_prob,
                )
            )
            semantic_allow = (
                semantic_prob.detach() if self.semantic_detach else semantic_prob
            )
            if self.straight_suppress_weight > 0:
                straight_factor = (
                    1.0
                    - self.straight_suppress_weight
                    * straight_suppress
                    * (1.0 - semantic_allow)
                ).clamp(0.0, 1.0)
                semantic_allow = semantic_allow * straight_factor
            active_cue = (low_crack_cue + self.gap_weight * gap_cue).clamp(0.0, 1.0)
            crack_cue = active_cue * semantic_allow
            gate_logits = self.spatial_gate(cues)
            detail_spatial = torch.sigmoid(gate_logits[:, 0:1]) * crack_cue
            stable_spatial = torch.sigmoid(gate_logits[:, 1:2]) * crack_cue

        detail_input = torch.cat([low_detail, detail_context, cues], dim=1)
        stable_input = torch.cat([low_stable, stable_context, cues], dim=1)
        detail_gate = (
            self.detail_gate_weight
            * detail_spatial
            * self.detail_channel_gate(detail_input)
        )
        stable_gate = (
            self.stable_gate_weight
            * stable_spatial
            * self.stable_channel_gate(stable_input)
        )
        scale = self.effective_scale()

        detail_update = self.detail_candidate(detail_input)
        stable_update = self.stable_candidate(stable_input)
        detail_out = low_detail + scale * detail_gate * detail_update
        stable_out = low_stable + scale * stable_gate * stable_update

        if not return_maps:
            return detail_out, stable_out
        stats = {
            "layer_refine_detail_gate": detail_spatial.detach(),
            "layer_refine_stable_gate": stable_spatial.detach(),
            "layer_refine_crack_cue": crack_cue.detach(),
            "layer_refine_detail_rate": detail_spatial.detach().mean(),
            "layer_refine_stable_rate": stable_spatial.detach().mean(),
            "layer_refine_scale": scale.detach(),
        }
        if self.mode == "semantic_gap":
            stats.update(
                {
                    "layer_refine_semantic_prob": semantic_prob.detach(),
                    "layer_refine_gap_cue": gap_cue.detach(),
                    "layer_refine_low_crack_cue": low_crack_cue.detach(),
                    "layer_refine_straight_suppress": straight_suppress.detach(),
                    "layer_refine_semantic_rate": semantic_prob.detach().mean(),
                    "layer_refine_gap_rate": gap_cue.detach().mean(),
                    "layer_refine_low_crack_rate": low_crack_cue.detach().mean(),
                    "layer_refine_straight_suppress_rate": straight_suppress.detach().mean(),
                }
            )
        return detail_out, stable_out, stats


class PresenceHead(nn.Module):
    """Global pooled binary presence head."""

    def __init__(self, in_channels: int, hidden_channels: int):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, hidden_channels),
            nn.GELU(),
            nn.Linear(hidden_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.pool(x).flatten(1))


class IdentityBridge(nn.Module):
    """No-op cross-stream bridge placeholder."""

    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return target


class AERModel(nn.Module):
    """Dual-stream encoder-decoder trunk for RGB-T crack segmentation.

    Input tensor layout:
      - ``x[:, 0:3]``: visible (RGB / detail) stream
      - ``x[:, 3:6]``: thermal infrared (stable) stream repeated to 3 channels
    """

    def __init__(
        self,
        channels: tuple[int, ...] = (24, 48, 96, 192),
        bottleneck_channels: int = 384,
        dropout: float = 0.1,
        use_bridges: bool = True,
        bridge_mode: str = "plain",
        refiner_mode: str = "plain",
        fusion_mode: str = "conflict_guided",
        conflict_cue_channels: int = 8,
        conflict_cue_weight: float = 1.0,
        conflict_local_kernel: int = 5,
        use_fit_conv: bool = True,
        fit_conv_points: int = 5,
        use_directional_fit_conv: bool = True,
        gate_descriptor_freq_size: int = 8,
        use_reparam: bool = True,
        deploy_reparam: bool = False,
        detail_conv_type: str | None = "rgb_detail_fit_conv",
        stable_conv_type: str | None = "ir_thermal_fit_conv",
        use_evidence_routing: bool = True,
        use_event_trigger: bool = True,
        trigger_threshold: float = 0.15,
        trigger_hard_inference: bool = False,
        trigger_block_size: int = 1,
        evidence_routing_levels: list[int] | None = None,
        force_no_suppress: bool = False,
        use_residual_calibration: bool = True,
        residual_calibration_insert: list[str] | None = None,
        residual_calibration_iters: int = 4,
        residual_calibration_identity_bias: float = 1.5,
        residual_calibration_eps: float = 1e-6,
        use_crack_layer_refine: bool = True,
        crack_layer_refine_levels: list[int] | None = None,
        crack_layer_refine_mid_ratio: float = 0.5,
        crack_layer_refine_scale_init: float = -3.0,
        crack_layer_refine_gate_bias: float = -1.0,
        crack_layer_refine_detail_weight: float = 1.0,
        crack_layer_refine_stable_weight: float = 1.0,
        crack_layer_refine_mode: str = "semantic_gap",
        crack_layer_refine_gap_weight: float = 0.6,
        crack_layer_refine_semantic_detach: bool = True,
        crack_layer_refine_straight_suppress_weight: float = 0.35,
        crack_layer_refine_max_scale: float | None = 0.25,
        crack_layer_refine_l2_stable_weight: float | None = None,
        fit_conv_learn_offsets: bool = True,
        fit_conv_direction_mixing: bool | None = None,
        sra_direction_mode: str = "adaptive",
    ):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.pool = nn.MaxPool2d(2, 2)
        self.use_bridges = bool(use_bridges)
        self.fusion_mode = str(fusion_mode or "late")
        if self.fusion_mode not in {"late", "conflict_guided"}:
            raise ValueError(
                f"Unsupported fusion_mode '{self.fusion_mode}'; use late or conflict_guided."
            )
        self.use_fit_conv = bool(use_fit_conv)
        self.use_directional_fit_conv = bool(use_directional_fit_conv)
        self.use_reparam = bool(use_reparam)
        self.detail_conv_type = detail_conv_type or "auto"
        self.stable_conv_type = stable_conv_type or "auto"
        self.use_evidence_routing = bool(use_evidence_routing)
        self.force_no_suppress = bool(force_no_suppress)
        self.sra_direction_mode = str(sra_direction_mode)
        self.fit_conv_learn_offsets = bool(fit_conv_learn_offsets)
        self.fit_conv_direction_mixing = fit_conv_direction_mixing
        self.evidence_routing_levels = set(evidence_routing_levels or [4, 3, 2])

        self.use_residual_calibration = bool(use_residual_calibration)
        if residual_calibration_insert is None:
            residual_calibration_insert = (
                ["aer"] if self.use_residual_calibration else []
            )
        if isinstance(residual_calibration_insert, str):
            residual_calibration_insert = [residual_calibration_insert]
        self.residual_calibration_insert = set(
            str(x).lower() for x in residual_calibration_insert
        )
        use_aer_dsrc = self.use_residual_calibration and (
            "aer" in self.residual_calibration_insert
        )
        self.residual_calibration_iters = int(residual_calibration_iters)
        self.residual_calibration_identity_bias = float(
            residual_calibration_identity_bias
        )
        self.residual_calibration_eps = float(residual_calibration_eps)

        self.use_crack_layer_refine = bool(use_crack_layer_refine)
        if isinstance(crack_layer_refine_levels, int):
            crack_layer_refine_levels = [crack_layer_refine_levels]
        self.crack_layer_refine_levels = set(crack_layer_refine_levels or [3, 2])
        self.crack_layer_refine_mode = str(
            crack_layer_refine_mode or "semantic_gap"
        ).lower()
        self.last_fusion_stats: list[dict] = []
        self.last_layer_refine_stats: list[dict] = []

        enc_kwargs = {
            "use_fit_conv": self.use_fit_conv,
            "fit_conv_points": fit_conv_points,
            "directional_fit_conv": self.use_directional_fit_conv,
            "use_reparam": self.use_reparam,
            "deploy_reparam": deploy_reparam,
            "gate_descriptor_freq_size": gate_descriptor_freq_size,
        }

        self.detail_enc1 = make_encoder_block(
            3, c1, self.detail_conv_type, **enc_kwargs
        )
        self.detail_enc2 = make_encoder_block(
            c1, c2, self.detail_conv_type, **enc_kwargs
        )
        self.detail_enc3 = make_encoder_block(
            c2, c3, self.detail_conv_type, **enc_kwargs
        )
        self.detail_enc4 = make_encoder_block(
            c3, c4, self.detail_conv_type, **enc_kwargs
        )

        self.stable_enc1 = make_encoder_block(
            3, c1, self.stable_conv_type, **enc_kwargs
        )
        self.stable_enc2 = make_encoder_block(
            c1, c2, self.stable_conv_type, **enc_kwargs
        )
        self.stable_enc3 = make_encoder_block(
            c2, c3, self.stable_conv_type, **enc_kwargs
        )
        self.stable_enc4 = make_encoder_block(
            c3, c4, self.stable_conv_type, **enc_kwargs
        )

        self.detail_bottleneck = ConvBottleneck(
            c4, bottleneck_channels, self.use_reparam, deploy_reparam
        )
        self.stable_bottleneck = ConvBottleneck(
            c4, bottleneck_channels, self.use_reparam, deploy_reparam
        )

        self.detail_dec4 = BilinearUpBlock(
            bottleneck_channels, c4, c4, self.use_reparam, deploy_reparam
        )
        self.detail_dec3 = BilinearUpBlock(c4, c3, c3, self.use_reparam, deploy_reparam)
        self.detail_dec2 = BilinearUpBlock(c3, c2, c2, self.use_reparam, deploy_reparam)
        self.detail_dec1 = BilinearUpBlock(c2, c1, c1, self.use_reparam, deploy_reparam)

        self.stable_dec4 = BilinearUpBlock(
            bottleneck_channels, c4, c4, self.use_reparam, deploy_reparam
        )
        self.stable_dec3 = BilinearUpBlock(c4, c3, c3, self.use_reparam, deploy_reparam)
        self.stable_dec2 = BilinearUpBlock(c3, c2, c2, self.use_reparam, deploy_reparam)
        self.stable_dec1 = BilinearUpBlock(c2, c1, c1, self.use_reparam, deploy_reparam)

        if self.use_bridges and self.use_evidence_routing:
            routing_kwargs = {
                "use_reparam": self.use_reparam,
                "deploy_reparam": deploy_reparam,
                "use_event_trigger": use_event_trigger,
                "trigger_threshold": trigger_threshold,
                "trigger_hard_inference": trigger_hard_inference,
                "trigger_block_size": trigger_block_size,
                "use_residual_calibration": use_aer_dsrc,
                "residual_calibration_iters": residual_calibration_iters,
                "residual_calibration_identity_bias": residual_calibration_identity_bias,
                "residual_calibration_eps": residual_calibration_eps,
                "force_no_suppress": self.force_no_suppress,
                "sra_direction_mode": self.sra_direction_mode,
            }

            def make_evidence_route(level: int, level_channels: int):
                if level not in self.evidence_routing_levels:
                    return None
                return AERBlock(level_channels, level=level, **routing_kwargs)

            self.evidence_route4 = make_evidence_route(4, c4)
            self.evidence_route3 = make_evidence_route(3, c3)
            self.evidence_route2 = make_evidence_route(2, c2)
            self.evidence_route1 = make_evidence_route(1, c1)
        else:
            self.evidence_route4 = None
            self.evidence_route3 = None
            self.evidence_route2 = None
            self.evidence_route1 = None

        self.detail4_to_stable1 = IdentityBridge()
        self.detail3_to_stable2 = IdentityBridge()
        self.stable2_to_detail3 = IdentityBridge()
        self.stable1_to_detail4 = IdentityBridge()

        refine_kwargs = {
            "mid_ratio": crack_layer_refine_mid_ratio,
            "scale_init": crack_layer_refine_scale_init,
            "gate_bias": crack_layer_refine_gate_bias,
            "detail_gate_weight": crack_layer_refine_detail_weight,
            "stable_gate_weight": crack_layer_refine_stable_weight,
            "mode": self.crack_layer_refine_mode,
            "gap_weight": crack_layer_refine_gap_weight,
            "semantic_detach": crack_layer_refine_semantic_detach,
            "straight_suppress_weight": crack_layer_refine_straight_suppress_weight,
            "max_scale": crack_layer_refine_max_scale,
            "use_reparam": self.use_reparam,
            "deploy_reparam": deploy_reparam,
        }
        self.layer_refine3 = (
            CrackLayerRefineBlock(c4, c3, **refine_kwargs)
            if self.use_crack_layer_refine and 3 in self.crack_layer_refine_levels
            else None
        )
        refine2_kwargs = dict(refine_kwargs)
        if crack_layer_refine_l2_stable_weight is not None:
            refine2_kwargs["stable_gate_weight"] = crack_layer_refine_l2_stable_weight
        self.layer_refine2 = (
            CrackLayerRefineBlock(c3, c2, **refine2_kwargs)
            if self.use_crack_layer_refine and 2 in self.crack_layer_refine_levels
            else None
        )

        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.detail_mask_head = nn.Conv2d(c1, 1, 1)
        self.stable_mask_head = nn.Conv2d(c1, 1, 1)

        if self.fusion_mode == "conflict_guided":
            self.fusion_head = ConflictGuidedFusionHead(
                c1,
                1,
                cue_channels=max(1, int(conflict_cue_channels)),
                cue_weight=conflict_cue_weight,
                local_kernel=conflict_local_kernel,
                use_reparam=self.use_reparam,
                deploy_reparam=deploy_reparam,
            )
        else:
            self.fusion_head = FeatureFusionHead(
                c1,
                1,
                use_reparam=self.use_reparam,
                deploy_reparam=deploy_reparam,
            )

        self.presence_head = PresenceHead(c1 * 2, max(c1, 16))
        self.model_name = "RAIDNet"
        self.variant = f"{bridge_mode}_{refiner_mode}_RAIDNet"

        for module in self.modules():
            if isinstance(module, FiTConv2d):
                module.learn_offsets = self.fit_conv_learn_offsets
                module.offset.requires_grad_(module.learn_offsets)
                if fit_conv_direction_mixing is not None:
                    module.direction_adaptive = bool(fit_conv_direction_mixing)
                    if module.direction_adaptive and module.orientation_gate is None:
                        raise ValueError(
                            "Direction mixing requires a DLSC orientation gate"
                        )
                    if module.orientation_gate is not None:
                        module.orientation_gate.requires_grad_(
                            module.direction_adaptive
                        )

    def encode_detail(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        e1 = self.detail_enc1(x)
        e2 = self.detail_enc2(self.pool(e1))
        e3 = self.detail_enc3(self.pool(e2))
        e4 = self.detail_enc4(self.pool(e3))
        return e1, e2, e3, e4

    def encode_stable(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        e1 = self.stable_enc1(x)
        e2 = self.stable_enc2(self.pool(e1))
        e3 = self.stable_enc3(self.pool(e2))
        e4 = self.stable_enc4(self.pool(e3))
        return e1, e2, e3, e4

    def apply_evidence_routing(
        self,
        module: AERBlock | None,
        level: int,
        detail_feat: torch.Tensor,
        stable_feat: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if module is None:
            return detail_feat, stable_feat
        detail_feat, stable_feat, stats = module(
            detail_feat, stable_feat, return_maps=True
        )
        stats["level"] = level
        self.last_fusion_stats.append(stats)
        return detail_feat, stable_feat

    def apply_layer_refine(
        self,
        module: CrackLayerRefineBlock | None,
        level: int,
        high_detail: torch.Tensor,
        high_stable: torch.Tensor,
        low_detail: torch.Tensor,
        low_stable: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if module is None:
            return low_detail, low_stable
        low_detail, low_stable, stats = module(
            high_detail,
            high_stable,
            low_detail,
            low_stable,
            return_maps=True,
        )
        stats["level"] = level
        self.last_layer_refine_stats.append(stats)
        return low_detail, low_stable

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.last_fusion_stats = []
        self.last_layer_refine_stats = []
        detail = x[:, :3]
        stable = x[:, 3:6]

        d1, d2, d3, d4 = self.encode_detail(detail)
        s1, s2, s3, s4 = self.encode_stable(stable)

        detail_b = self.detail_bottleneck(self.pool(d4))
        stable_b = self.stable_bottleneck(self.pool(s4))

        if self.use_evidence_routing:
            detail_y1 = self.detail_dec4(detail_b, d4)
            stable_y1 = self.stable_dec4(stable_b, s4)
            detail_y1, stable_y1 = self.apply_evidence_routing(
                self.evidence_route4, 4, detail_y1, stable_y1
            )

            detail_y2 = self.detail_dec3(detail_y1, d3)
            stable_y2 = self.stable_dec3(stable_y1, s3)
            detail_y2, stable_y2 = self.apply_layer_refine(
                self.layer_refine3, 3, detail_y1, stable_y1, detail_y2, stable_y2
            )
            detail_y2, stable_y2 = self.apply_evidence_routing(
                self.evidence_route3, 3, detail_y2, stable_y2
            )

            detail_y3 = self.detail_dec2(detail_y2, d2)
            stable_y3 = self.stable_dec2(stable_y2, s2)
            detail_y3, stable_y3 = self.apply_layer_refine(
                self.layer_refine2, 2, detail_y2, stable_y2, detail_y3, stable_y3
            )
            detail_y3, stable_y3 = self.apply_evidence_routing(
                self.evidence_route2, 2, detail_y3, stable_y3
            )

            detail_y4 = self.detail_dec1(detail_y3, d1)
            stable_y4 = self.stable_dec1(stable_y3, s1)
            detail_y4, stable_y4 = self.apply_evidence_routing(
                self.evidence_route1, 1, detail_y4, stable_y4
            )
            return self.dropout(detail_y4), self.dropout(stable_y4)

        stable_y1 = self.detail4_to_stable1(d4, self.stable_dec4(stable_b, s4))
        stable_y2 = self.detail3_to_stable2(d3, self.stable_dec3(stable_y1, s3))
        stable_y3 = self.stable_dec2(stable_y2, s2)
        stable_y4 = self.stable_dec1(stable_y3, s1)

        detail_y1 = self.detail_dec4(detail_b, d4)
        detail_y2 = self.detail_dec3(detail_y1, d3)
        detail_y3 = self.stable2_to_detail3(s2, self.detail_dec2(detail_y2, d2))
        detail_y4 = self.stable1_to_detail4(s1, self.detail_dec1(detail_y3, d1))
        return self.dropout(detail_y4), self.dropout(stable_y4)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        detail_feat, stable_feat = self.forward_features(x)
        detail_logits = self.detail_mask_head(detail_feat)
        stable_logits = self.stable_mask_head(stable_feat)
        if self.fusion_mode == "conflict_guided":
            logits = self.fusion_head(
                detail_feat, stable_feat, detail_logits, stable_logits
            )
        else:
            logits = self.fusion_head(detail_feat, stable_feat)

        if not return_aux:
            return logits

        fused_feat = torch.cat([detail_feat, stable_feat], dim=1)
        return {
            "logits": logits,
            "detail_logits": detail_logits,
            "stable_logits": stable_logits,
            "cls_logits": self.presence_head(fused_feat),
            "fusion_stats": self.last_fusion_stats,
            "layer_refine_stats": self.last_layer_refine_stats,
            "variant": self.variant,
        }

    def switch_to_deploy(self):
        for module in self.modules():
            if isinstance(module, ACRepConvBNAct):
                module.switch_to_deploy()
        return self


DualInspectionStream = AERModel
DIS = AERModel
DLSCConv2d = FiTConv2d
DLSC = FiTConv2d
SensorReliabilityArbiter = AERBlock
SRA = AERBlock
SRABlock = AERBlock
ConflictAwareMaskFusion = ConflictGuidedFusionHead
ConflictAwareFusionHead = ConflictGuidedFusionHead
HierarchicalDefectRefinement = CrackLayerRefineBlock
DefectLayerRefine = CrackLayerRefineBlock
HDR = CrackLayerRefineBlock


def make_dis_calibrated() -> AERModel:
    """Construct the full RAIDNet dual-stream trunk with default hyperparameters."""
    return AERModel(
        channels=(24, 48, 96, 192),
        bottleneck_channels=384,
        dropout=0.1,
        use_bridges=True,
        bridge_mode="plain",
        refiner_mode="plain",
        fusion_mode="conflict_guided",
        conflict_cue_channels=8,
        conflict_cue_weight=1.0,
        conflict_local_kernel=5,
        use_fit_conv=True,
        fit_conv_points=5,
        use_directional_fit_conv=True,
        detail_conv_type="rgb_detail_fit_conv",
        stable_conv_type="ir_thermal_fit_conv",
        use_evidence_routing=True,
        use_event_trigger=True,
        trigger_threshold=0.15,
        trigger_hard_inference=False,
        trigger_block_size=1,
        evidence_routing_levels=[4, 3, 2],
        use_residual_calibration=True,
        residual_calibration_insert=["aer"],
        residual_calibration_iters=4,
        residual_calibration_identity_bias=1.5,
        residual_calibration_eps=1.0e-6,
        use_crack_layer_refine=True,
        crack_layer_refine_levels=[3, 2],
        crack_layer_refine_mode="semantic_gap",
        crack_layer_refine_mid_ratio=0.5,
        crack_layer_refine_scale_init=-3.0,
        crack_layer_refine_gate_bias=-1.0,
        crack_layer_refine_gap_weight=0.6,
        crack_layer_refine_semantic_detach=True,
        crack_layer_refine_straight_suppress_weight=0.35,
        crack_layer_refine_max_scale=0.25,
        use_reparam=True,
        deploy_reparam=False,
        fit_conv_learn_offsets=True,
        fit_conv_direction_mixing=True,
        sra_direction_mode="adaptive",
        force_no_suppress=False,
    )


def build_backbone(cfg=None) -> AERModel:
    """Construct the default RAIDNet dual-stream backbone."""
    return make_dis_calibrated()


__all__ = [
    "ACRepConvBNAct",
    "ConvBNAct",
    "FiTConv2d",
    "SpatialFrequencyGateDescriptor",
    "RGBDetailFiTConvBlock",
    "IRThermalFiTConvBlock",
    "PlainEncoderBlock",
    "make_encoder_block",
    "ConvBottleneck",
    "BilinearUpBlock",
    "ResidualCalibrationGate",
    "AERBlock",
    "ProbabilityConflictCue",
    "LightContextPyramid",
    "FeatureFusionHead",
    "ConflictGuidedFusionHead",
    "FusionHead",
    "CrackLayerRefineBlock",
    "PresenceHead",
    "IdentityBridge",
    "AERModel",
    "DualInspectionStream",
    "DIS",
    "DLSCConv2d",
    "DLSC",
    "SensorReliabilityArbiter",
    "SRA",
    "SRABlock",
    "ConflictAwareMaskFusion",
    "ConflictAwareFusionHead",
    "HierarchicalDefectRefinement",
    "DefectLayerRefine",
    "HDR",
    "make_dis_calibrated",
    "build_backbone",
]
