"""RAIDNet: Residual-Aware Inter-modal Detail Network for RGB-T Crack Segmentation."""

from __future__ import annotations

from collections.abc import Mapping
import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.DLSC import (
    ACRepConvBNAct,
    ConvBNAct,
    DLSC,
    FiTConv2d,
    make_encoder_block,
)
from model.HDR import CrackLayerRefineBlock, HDR
from model.SRA import AERBlock, ResidualCalibrationGate, SRA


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


class ProbabilityConflictCue(nn.Module):
    """Information-geometric discrepancy cues on branch mask probabilities."""

    def __init__(self, local_kernel: int = 5, eps: float = 1e-6):
        super().__init__()
        self.local_kernel = int(local_kernel)
        self.eps = float(eps)

    def safe_prob(self, prob: torch.Tensor) -> torch.Tensor:
        return prob.clamp(self.eps, 1.0 - self.eps)

    def kl_bernoulli(self, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
        p, q = self.safe_prob(p), self.safe_prob(q)
        return p * (torch.log(p) - torch.log(q)) + (1.0 - p) * (
            torch.log(1.0 - p) - torch.log(1.0 - q)
        )

    def bernoulli_info_geometry(
        self, detail_prob: torch.Tensor, stable_prob: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p, q = self.safe_prob(detail_prob), self.safe_prob(stable_prob)
        m = self.safe_prob(0.5 * (p + q))
        js_div = (0.5 * self.kl_bernoulli(p, m) + 0.5 * self.kl_bernoulli(q, m)).clamp_min(
            0.0
        )
        affinity = torch.sqrt((p * q).clamp_min(self.eps)) + torch.sqrt(
            ((1.0 - p) * (1.0 - q)).clamp_min(self.eps)
        )
        hellinger = torch.sqrt((1.0 - affinity).clamp_min(0.0) + self.eps) - math.sqrt(
            self.eps
        )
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
        return F.avg_pool2d(prob, kernel_size=kernel, stride=1, padding=kernel // 2)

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

        js_div, hellinger = self.bernoulli_info_geometry(
            self.local_distribution(detail_prob), self.local_distribution(stable_prob)
        )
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
        self.mix = ConvBNAct(
            channels * 2 + self.extra_channels,
            channels,
            1,
            use_reparam=use_reparam,
            deploy=deploy_reparam,
        )
        self.context = LightContextPyramid(
            channels, use_reparam=use_reparam, deploy_reparam=deploy_reparam
        )
        self.modality_gate = nn.Sequential(
            ConvBNAct(
                channels * 3 + self.extra_channels,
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
                raise ValueError("FeatureFusionHead requires extra cues.")
            features.append(extra_cues)
            gate_features.append(extra_cues)

        context = self.context(self.mix(torch.cat(features, dim=1)))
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

    def forward(
        self,
        detail_feat: torch.Tensor,
        stable_feat: torch.Tensor,
        detail_logits: torch.Tensor,
        stable_logits: torch.Tensor,
    ) -> torch.Tensor:
        cues = (
            self.cue_proj(
                self.cue(detail_logits, stable_logits, detail_feat.shape[-2:])
            )
            * self.cue_weight
        )
        return self.fusion(detail_feat, stable_feat, cues)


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
    def forward(self, source: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return target


class DualInspectionStream(nn.Module):
    """Dual-stream encoder-decoder trunk of RAIDNet (DLSC + SRA + HDR + CMF).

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
        fusion_mode: str = "conflict_guided",
        conflict_cue_channels: int = 8,
        conflict_cue_weight: float = 1.0,
        conflict_local_kernel: int = 5,
        use_dlsc: bool = True,
        dlsc_points: int = 5,
        use_directional_dlsc: bool = True,
        dlsc_learn_offsets: bool = True,
        dlsc_direction_mixing: bool | None = True,
        detail_branch_type: str = "rgb_detail_stream",
        stable_branch_type: str = "ir_thermal_stream",
        gate_descriptor_freq_size: int = 8,
        use_sra: bool = True,
        sra_levels: list[int] | None = None,
        sra_direction_mode: str = "adaptive",
        force_no_suppress: bool = False,
        use_event_trigger: bool = True,
        trigger_threshold: float = 0.15,
        trigger_hard_inference: bool = False,
        trigger_block_size: int = 1,
        use_residual_calibration: bool = True,
        residual_calibration_iters: int = 4,
        residual_calibration_identity_bias: float = 1.5,
        residual_calibration_eps: float = 1e-6,
        use_hdr: bool = True,
        hdr_levels: list[int] | None = None,
        hdr_mode: str = "semantic_gap",
        hdr_mid_ratio: float = 0.5,
        hdr_scale_init: float = -3.0,
        hdr_gate_bias: float = -1.0,
        hdr_detail_weight: float = 1.0,
        hdr_stable_weight: float = 1.0,
        hdr_gap_weight: float = 0.6,
        hdr_semantic_detach: bool = True,
        hdr_straight_suppress_weight: float = 0.35,
        hdr_max_scale: float | None = 0.25,
        use_reparam: bool = True,
        deploy_reparam: bool = False,
    ):
        super().__init__()
        c1, c2, c3, c4 = (int(x) for x in channels)
        self.pool = nn.MaxPool2d(2, 2)
        self.use_bridges = bool(use_bridges)
        self.fusion_mode = str(fusion_mode or "conflict_guided")
        self.use_fit_conv = bool(use_dlsc)
        self.use_directional_fit_conv = bool(use_directional_dlsc)
        self.use_reparam = bool(use_reparam)
        self.use_evidence_routing = bool(use_sra)
        self.use_crack_layer_refine = bool(use_hdr)
        self.sra_levels = set(sra_levels or [4, 3, 2])
        self.crack_layer_refine_levels = set(hdr_levels or [3, 2])
        self.last_fusion_stats: list[dict] = []
        self.last_layer_refine_stats: list[dict] = []

        detail_type = detail_branch_type if self.use_fit_conv else "plain"
        stable_type = stable_branch_type if self.use_fit_conv else "plain"
        enc_kwargs = {
            "use_fit_conv": self.use_fit_conv,
            "fit_conv_points": dlsc_points,
            "directional_fit_conv": self.use_directional_fit_conv,
            "use_reparam": self.use_reparam,
            "deploy_reparam": deploy_reparam,
            "gate_descriptor_freq_size": gate_descriptor_freq_size,
        }

        self.detail_enc1 = make_encoder_block(3, c1, detail_type, **enc_kwargs)
        self.detail_enc2 = make_encoder_block(c1, c2, detail_type, **enc_kwargs)
        self.detail_enc3 = make_encoder_block(c2, c3, detail_type, **enc_kwargs)
        self.detail_enc4 = make_encoder_block(c3, c4, detail_type, **enc_kwargs)

        self.stable_enc1 = make_encoder_block(3, c1, stable_type, **enc_kwargs)
        self.stable_enc2 = make_encoder_block(c1, c2, stable_type, **enc_kwargs)
        self.stable_enc3 = make_encoder_block(c2, c3, stable_type, **enc_kwargs)
        self.stable_enc4 = make_encoder_block(c3, c4, stable_type, **enc_kwargs)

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
            sra_kwargs = {
                "use_reparam": self.use_reparam,
                "deploy_reparam": deploy_reparam,
                "use_event_trigger": use_event_trigger,
                "trigger_threshold": trigger_threshold,
                "trigger_hard_inference": trigger_hard_inference,
                "trigger_block_size": trigger_block_size,
                "use_residual_calibration": use_residual_calibration,
                "residual_calibration_iters": residual_calibration_iters,
                "residual_calibration_identity_bias": residual_calibration_identity_bias,
                "residual_calibration_eps": residual_calibration_eps,
                "force_no_suppress": force_no_suppress,
                "sra_direction_mode": sra_direction_mode,
            }
            self.evidence_route4 = (
                AERBlock(c4, level=4, **sra_kwargs) if 4 in self.sra_levels else None
            )
            self.evidence_route3 = (
                AERBlock(c3, level=3, **sra_kwargs) if 3 in self.sra_levels else None
            )
            self.evidence_route2 = (
                AERBlock(c2, level=2, **sra_kwargs) if 2 in self.sra_levels else None
            )
            self.evidence_route1 = (
                AERBlock(c1, level=1, **sra_kwargs) if 1 in self.sra_levels else None
            )
        else:
            self.evidence_route4 = None
            self.evidence_route3 = None
            self.evidence_route2 = None
            self.evidence_route1 = None

        self.detail4_to_stable1 = IdentityBridge()
        self.detail3_to_stable2 = IdentityBridge()
        self.stable2_to_detail3 = IdentityBridge()
        self.stable1_to_detail4 = IdentityBridge()

        hdr_kwargs = {
            "mid_ratio": hdr_mid_ratio,
            "scale_init": hdr_scale_init,
            "gate_bias": hdr_gate_bias,
            "detail_gate_weight": hdr_detail_weight,
            "stable_gate_weight": hdr_stable_weight,
            "mode": hdr_mode,
            "gap_weight": hdr_gap_weight,
            "semantic_detach": hdr_semantic_detach,
            "straight_suppress_weight": hdr_straight_suppress_weight,
            "max_scale": hdr_max_scale,
            "use_reparam": self.use_reparam,
            "deploy_reparam": deploy_reparam,
        }
        self.layer_refine3 = (
            CrackLayerRefineBlock(c4, c3, **hdr_kwargs)
            if self.use_crack_layer_refine and 3 in self.crack_layer_refine_levels
            else None
        )
        self.layer_refine2 = (
            CrackLayerRefineBlock(c3, c2, **hdr_kwargs)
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
                c1, 1, use_reparam=self.use_reparam, deploy_reparam=deploy_reparam
            )

        self.presence_head = PresenceHead(c1 * 2, max(c1, 16))

        for module in self.modules():
            if isinstance(module, FiTConv2d):
                module.learn_offsets = bool(dlsc_learn_offsets)
                module.offset.requires_grad_(module.learn_offsets)
                if dlsc_direction_mixing is not None:
                    module.direction_adaptive = bool(dlsc_direction_mixing)
                    if module.orientation_gate is not None:
                        module.orientation_gate.requires_grad_(
                            module.direction_adaptive
                        )

    def _route(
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

    def _refine(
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
            high_detail, high_stable, low_detail, low_stable, return_maps=True
        )
        stats["level"] = level
        self.last_layer_refine_stats.append(stats)
        return low_detail, low_stable

    def forward_features(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        self.last_fusion_stats = []
        self.last_layer_refine_stats = []
        detail, stable = x[:, :3], x[:, 3:6]

        d1 = self.detail_enc1(detail)
        d2 = self.detail_enc2(self.pool(d1))
        d3 = self.detail_enc3(self.pool(d2))
        d4 = self.detail_enc4(self.pool(d3))

        s1 = self.stable_enc1(stable)
        s2 = self.stable_enc2(self.pool(s1))
        s3 = self.stable_enc3(self.pool(s2))
        s4 = self.stable_enc4(self.pool(s3))

        detail_b = self.detail_bottleneck(self.pool(d4))
        stable_b = self.stable_bottleneck(self.pool(s4))

        if self.use_evidence_routing:
            detail_y1 = self.detail_dec4(detail_b, d4)
            stable_y1 = self.stable_dec4(stable_b, s4)
            detail_y1, stable_y1 = self._route(
                self.evidence_route4, 4, detail_y1, stable_y1
            )

            detail_y2 = self.detail_dec3(detail_y1, d3)
            stable_y2 = self.stable_dec3(stable_y1, s3)
            detail_y2, stable_y2 = self._refine(
                self.layer_refine3, 3, detail_y1, stable_y1, detail_y2, stable_y2
            )
            detail_y2, stable_y2 = self._route(
                self.evidence_route3, 3, detail_y2, stable_y2
            )

            detail_y3 = self.detail_dec2(detail_y2, d2)
            stable_y3 = self.stable_dec2(stable_y2, s2)
            detail_y3, stable_y3 = self._refine(
                self.layer_refine2, 2, detail_y2, stable_y2, detail_y3, stable_y3
            )
            detail_y3, stable_y3 = self._route(
                self.evidence_route2, 2, detail_y3, stable_y3
            )

            detail_y4 = self.detail_dec1(detail_y3, d1)
            stable_y4 = self.stable_dec1(stable_y3, s1)
            detail_y4, stable_y4 = self._route(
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
        }

    def switch_to_deploy(self):
        for module in self.modules():
            if isinstance(module, ACRepConvBNAct):
                module.switch_to_deploy()
        return self


AERModel = DualInspectionStream


class RAIDNet(nn.Module):
    """Top-level RAIDNet model mapping ``(B, 6, H, W) -> (B, 1, H, W)``."""

    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        output = self.backbone(x, return_aux=return_aux)
        if return_aux:
            return output["logits"], {"backbone_aux": output}
        return output

    def switch_to_deploy(self):
        self.backbone.switch_to_deploy()
        return self


def build_model(cfg: Mapping[str, Any] | None = None) -> DualInspectionStream:
    """Build the dual-stream trunk from a model/backbone configuration block."""
    raw = dict(cfg or {})
    if "backbone" in raw and isinstance(raw["backbone"], Mapping):
        raw = dict(raw["backbone"])
    elif "model" in raw and isinstance(raw["model"], Mapping):
        raw = dict(raw["model"])

    sra_levels = raw.get("sra_levels", raw.get("evidence_routing_levels", [4, 3, 2]))
    hdr_levels = raw.get("hdr_levels", raw.get("crack_layer_refine_levels", [3, 2]))
    return DualInspectionStream(
        channels=tuple(raw.get("channels", (24, 48, 96, 192))),
        bottleneck_channels=int(raw.get("bottleneck_channels", 384)),
        dropout=float(raw.get("dropout", 0.1)),
        use_bridges=bool(raw.get("use_bridges", True)),
        fusion_mode=str(raw.get("fusion_mode", "conflict_guided")),
        conflict_cue_channels=int(raw.get("conflict_cue_channels", 8)),
        conflict_cue_weight=float(raw.get("conflict_cue_weight", 1.0)),
        conflict_local_kernel=int(raw.get("conflict_local_kernel", 5)),
        use_dlsc=bool(raw.get("use_dlsc", True)),
        dlsc_points=int(raw.get("dlsc_points", 5)),
        use_directional_dlsc=bool(raw.get("use_directional_dlsc", True)),
        dlsc_learn_offsets=bool(raw.get("dlsc_learn_offsets", True)),
        dlsc_direction_mixing=raw.get("dlsc_direction_mixing", True),
        detail_branch_type=str(raw.get("detail_branch_type", "rgb_detail_stream")),
        stable_branch_type=str(raw.get("stable_branch_type", "ir_thermal_stream")),
        use_sra=bool(raw.get("use_sra", True)),
        sra_levels=[int(x) for x in sra_levels],
        sra_direction_mode=str(raw.get("sra_direction_mode", "adaptive")),
        force_no_suppress=bool(raw.get("force_no_suppress", False)),
        use_event_trigger=bool(raw.get("use_event_trigger", True)),
        trigger_threshold=float(raw.get("trigger_threshold", 0.15)),
        trigger_hard_inference=bool(raw.get("trigger_hard_inference", False)),
        trigger_block_size=int(raw.get("trigger_block_size", 1)),
        use_residual_calibration=bool(raw.get("use_residual_calibration", True)),
        residual_calibration_iters=int(raw.get("residual_calibration_iters", 4)),
        residual_calibration_identity_bias=float(
            raw.get("residual_calibration_identity_bias", 1.5)
        ),
        residual_calibration_eps=float(raw.get("residual_calibration_eps", 1e-6)),
        use_hdr=bool(raw.get("use_hdr", True)),
        hdr_levels=[int(x) for x in hdr_levels],
        hdr_mode=str(raw.get("hdr_mode", "semantic_gap")),
        hdr_mid_ratio=float(raw.get("hdr_mid_ratio", 0.5)),
        hdr_scale_init=float(raw.get("hdr_scale_init", -3.0)),
        hdr_gate_bias=float(raw.get("hdr_gate_bias", -1.0)),
        hdr_gap_weight=float(raw.get("hdr_gap_weight", 0.6)),
        hdr_semantic_detach=bool(raw.get("hdr_semantic_detach", True)),
        hdr_straight_suppress_weight=float(
            raw.get("hdr_straight_suppress_weight", 0.35)
        ),
        hdr_max_scale=raw.get("hdr_max_scale", 0.25),
        use_reparam=bool(raw.get("use_reparam", True)),
        deploy_reparam=bool(raw.get("deploy_reparam", False)),
    )


def build_raidnet(
    cfg: Mapping[str, Any] | None = None, device: Optional[torch.device] = None
) -> RAIDNet:
    """Build wrapped RAIDNet from configuration."""
    model = RAIDNet(backbone=build_model(cfg))
    if device is not None:
        model = model.to(device)
    return model


def _extract_state_dict(state: Mapping[str, Any]) -> dict[str, Any]:
    current: Any = state
    for key in ("model", "state_dict", "model_state_dict", "weights"):
        if (
            isinstance(current, Mapping)
            and key in current
            and isinstance(current[key], Mapping)
        ):
            current = current[key]
            break
    if not isinstance(current, Mapping) or not current:
        raise ValueError("Checkpoint does not contain a valid model state_dict.")
    return {str(k): v for k, v in current.items()}


def strip_module_prefix(state: Mapping[str, Any]) -> dict[str, Any]:
    result = {str(k): v for k, v in state.items()}
    while result and all(k.startswith("module.") for k in result):
        result = {k[7:]: v for k, v in result.items()}
    return result


def load_raid_state_dict(
    model: nn.Module,
    state: Mapping[str, Any],
    strict: bool = True,
) -> tuple[list[str], list[str]]:
    """Load single-GPU or DDP checkpoints into ``DualInspectionStream`` or ``RAIDNet``."""
    base = strip_module_prefix(_extract_state_dict(state))
    candidates = [base]
    if all(k.startswith("model.") for k in base):
        candidates.append({k[6:]: v for k, v in base.items()})
    if all(k.startswith("backbone.") for k in base):
        candidates.append({k[9:]: v for k, v in base.items()})
    else:
        candidates.append({f"backbone.{k}": v for k, v in base.items()})
    if all(k.startswith("model.backbone.") for k in base):
        candidates.append({k[6:]: v for k, v in base.items()})

    target = model.state_dict()

    def _score(cand: Mapping[str, Any]) -> tuple[int, int]:
        exact = sum(
            1
            for k, v in cand.items()
            if k in target
            and hasattr(v, "shape")
            and tuple(v.shape) == tuple(target[k].shape)
        )
        names = sum(1 for k in cand if k in target)
        return exact, names

    best = max(candidates, key=_score)
    if _score(best)[0] == 0:
        raise RuntimeError("No checkpoint parameters match the current model.")

    missing, unexpected = model.load_state_dict(best, strict=False)
    missing, unexpected = list(missing), list(unexpected)
    if strict and (missing or unexpected):
        raise RuntimeError(
            f"state_dict mismatch missing={missing} unexpected={unexpected}"
        )
    return missing, unexpected


__all__ = [
    "RAIDNet",
    "DualInspectionStream",
    "AERModel",
    "DLSC",
    "SRA",
    "HDR",
    "ConflictGuidedFusionHead",
    "ResidualCalibrationGate",
    "build_model",
    "build_raidnet",
    "load_raid_state_dict",
    "strip_module_prefix",
]
