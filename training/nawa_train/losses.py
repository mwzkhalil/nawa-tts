"""Spectral reconstruction losses for vocoder training."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from nawa.model.audio import LogMel


def _mag(spec: torch.Tensor) -> torch.Tensor:
    """Magnitude with a finite gradient at exact zeros (|z| has an undefined gradient at 0)."""
    return torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-12).clamp(min=1e-7)


class MultiResolutionSTFTLoss(nn.Module):
    """Spectral convergence + log-magnitude L1 at several resolutions (Parallel WaveGAN)."""

    def __init__(self, resolutions: tuple[tuple[int, int, int], ...] = ((512, 128, 512), (1024, 256, 1024),
                                                                          (2048, 512, 2048))) -> None:
        super().__init__()
        self.resolutions = resolutions
        for i, (_, _, w) in enumerate(resolutions):
            self.register_buffer(f"win{i}", torch.hann_window(w), persistent=False)

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        loss = y.new_zeros(())
        for i, (n_fft, hop, win) in enumerate(self.resolutions):
            w = getattr(self, f"win{i}")
            s_hat = _mag(torch.stft(y_hat.float(), n_fft, hop, win, w, return_complex=True))
            s = _mag(torch.stft(y.float(), n_fft, hop, win, w, return_complex=True))
            # batch-level Frobenius norms, as in Parallel WaveGAN: robust to near-silent segments
            sc = torch.linalg.norm(s - s_hat) / torch.linalg.norm(s).clamp(min=1e-7)
            mag = F.l1_loss(torch.log(s_hat), torch.log(s))
            loss = loss + sc + mag
        return loss / len(self.resolutions)


class MelLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mel = LogMel()

    def forward(self, y_hat: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return F.l1_loss(self.mel(y_hat), self.mel(y))
