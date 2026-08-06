"""HIREG — Hybrid Infrared Residual Enhance Gate (RAID-Net frontend novelty).

Single PnP IR-dominant front-end placed **before** the dual-stream trunk backbone:
  - DeepRFT / Res-FFT (AAAI'23): learnable low/high frequency residual on IR
  - MLWNet Haar DWT (CVPR'24): oriented LL/LH/HL/HH residual on IR
  - Information gate (IDAG / channel-denoise motif): RGB–IR confidence gating
  - IR-fail fail-safe + soft RGB suppress (RAID industrial robustness)

Input/Output: (B,6,H,W) RGB||IR → gated RGB||enhanced IR.
"""

from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _haar_dwt2(x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One-level Haar DWT. Pads odd spatial dims with replicate."""
    _, _, h, w = x.shape
    pad_h = h % 2
    pad_w = w % 2
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode="replicate")
    x00 = x[:, :, 0::2, 0::2]
    x01 = x[:, :, 0::2, 1::2]
    x10 = x[:, :, 1::2, 0::2]
    x11 = x[:, :, 1::2, 1::2]
    s = 0.5
    ll = (x00 + x01 + x10 + x11) * s
    lh = (x00 - x01 + x10 - x11) * s
    hl = (x00 + x01 - x10 - x11) * s
    hh = (x00 - x01 - x10 + x11) * s
    return ll, lh, hl, hh


def _haar_idwt2(
    ll: torch.Tensor,
    lh: torch.Tensor,
    hl: torch.Tensor,
    hh: torch.Tensor,
    size_hw: Tuple[int, int],
) -> torch.Tensor:
    """Inverse Haar DWT; crop to original H×W."""
    b, c, h, w = ll.shape
    out = ll.new_zeros(b, c, h * 2, w * 2)
    a = ll + lh + hl + hh
    b01 = ll - lh + hl - hh
    b10 = ll + lh - hl - hh
    b11 = ll - lh - hl + hh
    out[:, :, 0::2, 0::2] = a * 0.5
    out[:, :, 0::2, 1::2] = b01 * 0.5
    out[:, :, 1::2, 0::2] = b10 * 0.5
    out[:, :, 1::2, 1::2] = b11 * 0.5
    oh, ow = size_hw
    return out[:, :, :oh, :ow]


class _FFTResidual(nn.Module):
    """DeepRFT-lite: FFT split → band proj → soft select → spatial residual."""

    def __init__(self, channels: int, mid: int, radius_ratio: float = 0.25):
        super().__init__()
        self.radius_ratio = float(radius_ratio)
        self.low_proj = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(mid, channels, 1, bias=False),
        )
        self.high_proj = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(mid, channels, 1, bias=False),
        )
        # Soft ReLU-style frequency selection (DeepRFT spirit)
        self.freq_act = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(mid, channels, 1, bias=True),
            nn.Sigmoid(),
        )
        self.mix = nn.Sequential(
            nn.Linear(channels * 2, mid),
            nn.GELU(),
            nn.Linear(mid, 2),
        )
        self.out = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.out.weight)

    def _split(self, x: torch.Tensor):
        """Low/high split relative to DC at (0,0) for rfft2 (not geometric center)."""
        fft = torch.fft.rfft2(x.float(), norm="ortho")
        _, _, h, w2 = fft.shape
        # Toroidal distance on height (Nyquist wrap); xx already starts at DC=0 for rfft
        yy = torch.arange(h, device=x.device, dtype=torch.float32)
        yy = torch.minimum(yy, (h - yy).clamp_min(0)).view(1, 1, h, 1)
        xx = torch.arange(w2, device=x.device, dtype=torch.float32).view(1, 1, 1, w2)
        rad = torch.sqrt(yy ** 2 + xx ** 2)
        rad_max = float(max(h // 2, max(w2 - 1, 1)))
        mask_low = (rad <= self.radius_ratio * rad_max).to(fft.dtype)
        low = torch.fft.irfft2(fft * mask_low, s=x.shape[-2:], norm="ortho").to(dtype=x.dtype)
        high = torch.fft.irfft2(fft * (1.0 - mask_low), s=x.shape[-2:], norm="ortho").to(dtype=x.dtype)
        return low, high

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        low, high = self._split(x)
        low_f = self.low_proj(low)
        high_f = self.high_proj(high)
        # Soft band selection before mix
        low_f = low_f * self.freq_act(low_f)
        high_f = high_f * self.freq_act(high_f)
        pooled = torch.cat(
            [
                F.adaptive_avg_pool2d(low_f, 1).flatten(1),
                F.adaptive_avg_pool2d(high_f, 1).flatten(1),
            ],
            dim=1,
        )
        w = torch.softmax(self.mix(pooled), dim=-1)
        fused = w[:, 0:1, None, None] * low_f + w[:, 1:2, None, None] * high_f
        return self.out(fused)


class _WaveletResidual(nn.Module):
    """MLWNet-lite: Haar bands → 1×1 mix → iDWT residual (oriented crack cues)."""

    def __init__(self, channels: int, mid: int):
        super().__init__()
        # 4 bands × C → mix per spatial location via 1×1 on concatenated bands
        self.band_mix = nn.Sequential(
            nn.Conv2d(channels * 4, mid, 1, bias=False),
            nn.GELU(),
            nn.Conv2d(mid, channels * 4, 1, bias=False),
        )
        self.out = nn.Conv2d(channels, channels, 1, bias=False)
        nn.init.zeros_(self.out.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h0, w0 = x.shape[-2:]
        ll, lh, hl, hh = _haar_dwt2(x)
        cat = torch.cat([ll, lh, hl, hh], dim=1)
        mixed = self.band_mix(cat)
        c = x.shape[1]
        ll2, lh2, hl2, hh2 = mixed[:, 0:c], mixed[:, c : 2 * c], mixed[:, 2 * c : 3 * c], mixed[:, 3 * c :]
        rec = _haar_idwt2(ll2, lh2, hl2, hh2, (h0, w0))
        return self.out(rec)


class HybridIREnhanceGate(nn.Module):
    """Single hybrid PnP for TIE: IR (FFT ⊕ Wavelet) residual + RGB/IR info gate."""

    def __init__(
        self,
        channels: int = 3,
        mid: int = 16,
        radius_ratio: float = 0.25,
        ir_fail_threshold: float = 0.20,
        rgb_suppress_threshold: float = 0.35,
    ):
        super().__init__()
        self.ir_fail_threshold = float(ir_fail_threshold)
        self.rgb_suppress_threshold = float(rgb_suppress_threshold)

        self.fft_branch = _FFTResidual(channels, mid, radius_ratio=radius_ratio)
        self.wav_branch = _WaveletResidual(channels, mid)
        # Learnable blend between FFT and wavelet residuals (starts near 0.5)
        self.branch_logit = nn.Parameter(torch.zeros(1))

        self.gate_enc = nn.Sequential(
            nn.Conv2d(6, mid, 3, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
            nn.Conv2d(mid, mid, 3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.gate_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(mid, mid),
            nn.GELU(),
            nn.Linear(mid, 2),
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        rgb = x[:, :3]
        ir = x[:, 3:6]

        fft_res = self.fft_branch(ir)
        wav_res = self.wav_branch(ir)
        alpha = torch.sigmoid(self.branch_logit)
        ir_enh = ir + alpha * fft_res + (1.0 - alpha) * wav_res

        fused_in = torch.cat([rgb, ir_enh], dim=1)
        conf = torch.sigmoid(self.gate_head(self.gate_enc(fused_in)))
        rgb_c = conf[:, 0]
        ir_c = conf[:, 1]

        # Soft RGB suppress when RGB confidence is low (normal dual mode)
        rgb_scale = torch.where(
            rgb_c < self.rgb_suppress_threshold,
            rgb_c.clamp(0.05, 1.0),
            torch.ones_like(rgb_c),
        )
        fail = ir_c < self.ir_fail_threshold
        # IR-fail fail-safe (FSM-aligned): keep/boost RGB, attenuate IR — never zero RGB
        rgb_scale = torch.where(fail, torch.ones_like(rgb_scale), rgb_scale)
        ir_scale = torch.where(
            fail,
            (ir_c / max(self.ir_fail_threshold, 1e-6)).clamp(0.05, 0.5),
            1.0 + 0.15 * ir_c,
        )

        rgb_out = rgb * rgb_scale.view(-1, 1, 1, 1)
        ir_out = ir_enh * ir_scale.view(-1, 1, 1, 1)
        out = torch.cat([rgb_out, ir_out], dim=1)

        stats = {
            "rgb_confidence": rgb_c,
            "ir_confidence": ir_c,
            "ir_fail": fail.to(dtype=rgb.dtype),
            "rgb_scale": rgb_scale,
            "ir_scale": ir_scale,
            "fft_wav_alpha": alpha.detach().expand(x.shape[0]),
        }
        return out, stats

    def switch_to_deploy(self):
        return self


# Alias for paper naming
HIREG = HybridIREnhanceGate

__all__ = ["HybridIREnhanceGate", "HIREG"]
