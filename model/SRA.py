"""Selective Residual Allocation (SRA) module for cross-modal interaction."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.DLSC import ConvBNAct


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
        out = x + p[0, 1] * (candidate - x)

        if return_matrix:
            return out, p
        return out


class AERBlock(nn.Module):
    """Selective Residual Allocation (SRA) module.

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
        trigger_hard_inference: bool = False,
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
                stable_feat, stable_candidate, return_matrix=True
            )
            detail_out, detail_dsrc_matrix = self.dsrc_detail(
                detail_feat, detail_candidate, return_matrix=True
            )
        else:
            stable_out, detail_out = stable_candidate, detail_candidate
            stable_dsrc_matrix = detail_dsrc_matrix = None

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


SRA = AERBlock
SRABlock = AERBlock

__all__ = [
    "ResidualCalibrationGate",
    "AERBlock",
    "SRA",
    "SRABlock",
]
