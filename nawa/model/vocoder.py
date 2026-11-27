"""Compact frame-rate vocoder with an inverse-STFT head.

A ConvNeXt backbone runs at mel frame rate (as in Vocos) and predicts a
log-magnitude and phase spectrum, which is turned into a waveform by an
inverse STFT. The inverse STFT is implemented with a fixed transposed
convolution so that the model exports to ONNX without ``torch.istft``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class VocoderConfig:
    n_mels: int = 80
    dim: int = 192
    intermediate: int = 576
    layers: int = 8
    kernel: int = 7
    n_fft: int = 1024
    hop: int = 256


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, inter: int, kernel: int, layer_scale: float) -> None:
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel, padding=kernel // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pw1 = nn.Linear(dim, inter)
        self.pw2 = nn.Linear(inter, dim)
        self.gamma = nn.Parameter(layer_scale * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.dw(x).transpose(1, 2)
        y = self.pw2(F.gelu(self.pw1(self.norm(y))))
        return x + (self.gamma * y).transpose(1, 2)


class ISTFT(nn.Module):
    """Inverse STFT (centred, Hann window) as a transposed convolution.

    Input real/imag spectra (B, n_fft//2+1, T) -> waveform (B, hop * (T - 1)).
    """

    def __init__(self, n_fft: int, hop: int) -> None:
        super().__init__()
        self.n_fft, self.hop = n_fft, hop
        n_bins = n_fft // 2 + 1
        n = np.arange(n_fft)
        k = np.arange(n_bins)
        ang = 2 * np.pi * k[:, None] * n[None, :] / n_fft
        scale = np.full(n_bins, 2.0)
        scale[0] = 1.0
        scale[-1] = 1.0
        win = np.hanning(n_fft + 1)[:-1]  # periodic Hann, as torch.hann_window
        cos_b = scale[:, None] * np.cos(ang) / n_fft * win[None]
        sin_b = -scale[:, None] * np.sin(ang) / n_fft * win[None]
        basis = np.concatenate([cos_b, sin_b], 0)[:, None, :]  # (2*n_bins, 1, n_fft)
        self.register_buffer("basis", torch.from_numpy(basis).float(), persistent=False)
        self.register_buffer("win_sq", torch.from_numpy(win**2).float()[None, None], persistent=False)

    def forward(self, real: torch.Tensor, imag: torch.Tensor) -> torch.Tensor:
        spec = torch.cat([real, imag], dim=1)
        y = F.conv_transpose1d(spec, self.basis, stride=self.hop)
        env = F.conv_transpose1d(torch.ones_like(real[:, :1]), self.win_sq, stride=self.hop)
        y = y / env.clamp(min=1e-8)
        pad = self.n_fft // 2
        T = real.shape[-1]
        return y[:, 0, pad : pad + self.hop * (T - 1)]


class NawaVocoder(nn.Module):
    def __init__(self, cfg: VocoderConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg = cfg or VocoderConfig()
        self.embed = nn.Conv1d(cfg.n_mels, cfg.dim, cfg.kernel, padding=cfg.kernel // 2)
        self.norm = nn.LayerNorm(cfg.dim, eps=1e-6)
        self.blocks = nn.ModuleList(
            ConvNeXtBlock(cfg.dim, cfg.intermediate, cfg.kernel, 1.0 / cfg.layers) for _ in range(cfg.layers)
        )
        self.final_norm = nn.LayerNorm(cfg.dim, eps=1e-6)
        self.n_bins = cfg.n_fft // 2 + 1
        self.head = nn.Linear(cfg.dim, 2 * self.n_bins)
        self.istft = ISTFT(cfg.n_fft, cfg.hop)

    def forward(self, mel: torch.Tensor) -> torch.Tensor:
        """mel (B, n_mels, T) -> waveform (B, hop * (T - 1)); centred frames make this the source length."""
        x = self.embed(mel)
        x = self.norm(x.transpose(1, 2)).transpose(1, 2)
        for b in self.blocks:
            x = b(x)
        x = self.head(self.final_norm(x.transpose(1, 2))).transpose(1, 2)
        log_mag, phase = x[:, : self.n_bins], x[:, self.n_bins :]
        mag = torch.exp(log_mag.clamp(max=7.0))
        # phase is predicted as an unconstrained angle; cos/sin keep it periodic
        return self.istft(mag * torch.cos(phase), mag * torch.sin(phase))
