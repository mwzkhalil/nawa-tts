"""Log-mel feature extraction shared by the acoustic model, vocoder and losses."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import torch
import torch.nn as nn


@dataclass(frozen=True)
class AudioConfig:
    sample_rate: int = 22050
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int = 1024
    n_mels: int = 80
    f_min: float = 0.0
    f_max: float = 11025.0


class LogMel(nn.Module):
    """Centred STFT -> mel -> natural log, matching librosa's Slaney mel filters.

    Frame ``i`` is centred on sample ``i * hop_length`` so ``n_frames = n // hop + 1``.
    """

    def __init__(self, cfg: AudioConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg or AudioConfig()
        c = self.cfg
        fb = librosa.filters.mel(sr=c.sample_rate, n_fft=c.n_fft, n_mels=c.n_mels, fmin=c.f_min, fmax=c.f_max)
        self.register_buffer("mel_basis", torch.from_numpy(fb).float(), persistent=False)
        self.register_buffer("window", torch.hann_window(c.win_length), persistent=False)

    def magnitude(self, wav: torch.Tensor) -> torch.Tensor:
        c = self.cfg
        spec = torch.stft(wav.float(), c.n_fft, c.hop_length, c.win_length, self.window,
                          center=True, pad_mode="reflect", return_complex=True)
        return torch.sqrt(torch.view_as_real(spec).pow(2).sum(-1) + 1e-9)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: (B, T) or (T,) -> log-mel (B, n_mels, frames)."""
        squeeze = wav.dim() == 1
        if squeeze:
            wav = wav[None]
        mel = torch.matmul(self.mel_basis, self.magnitude(wav))
        out = torch.log(torch.clamp(mel, min=1e-5))
        return out[0] if squeeze else out
