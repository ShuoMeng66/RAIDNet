"""Hierarchical Detail Refinement (HDR) module between decoder stages."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from model.DLSC import ConvBNAct


class CrackLayerRefineBlock(nn.Module):
    """Hierarchical Detail Refinement (HDR) module."""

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
            raise ValueError(f"Unsupported HDR mode '{self.mode}'.")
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
        semantic_prob = gap_cue = low_crack_cue = straight_suppress = None

        if self.mode == "legacy":
            cues, crack_cue = self.make_legacy_cues(low_detail, low_stable)
            gate_logits = self.spatial_gate(cues)
            detail_spatial = torch.sigmoid(gate_logits[:, 0:1]) * crack_cue
            stable_spatial = torch.sigmoid(gate_logits[:, 1:2]) * crack_cue
        else:
            semantic_prob = self.semantic_map(detail_context, stable_context)
            cues, low_crack_cue, gap_cue, _, straight_suppress = (
                self.make_semantic_gap_cues(low_detail, low_stable, semantic_prob)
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

        detail_out = low_detail + scale * detail_gate * self.detail_candidate(
            detail_input
        )
        stable_out = low_stable + scale * stable_gate * self.stable_candidate(
            stable_input
        )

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
                }
            )
        return detail_out, stable_out, stats


HDR = CrackLayerRefineBlock

__all__ = [
    "CrackLayerRefineBlock",
    "HDR",
]
