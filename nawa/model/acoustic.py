"""Nawa acoustic model: a compact speaker-conditioned non-autoregressive TTS model.

Text tokens -> transformer encoder -> token-level duration / pitch / energy
prediction -> length regulation -> transformer decoder -> 80-bin log-mel.
The design follows FastSpeech 2 / FastPitch with token-level prosody targets,
reduced widths, and a jointly trained unsupervised aligner (training only).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from nawa.model.aligner import (
    AlignmentEncoder,
    beta_binomial_prior_torch,
    bin_loss,
    forward_sum_loss,
    hard_alignment,
)


@dataclass
class AcousticConfig:
    vocab_size: int = 64
    n_speakers: int = 2
    d_model: int = 192
    n_heads: int = 2
    ffn_dim: int = 768
    ffn_kernel: int = 3
    enc_layers: int = 4
    dec_layers: int = 4
    dropout: float = 0.1
    predictor_dim: int = 192
    predictor_kernel: int = 3
    n_mels: int = 80
    use_speaker: bool = True
    use_variance: bool = True  # pitch + energy conditioning
    # normalisation statistics (filled from data/stats.json)
    logf0_mean: list[float] = field(default_factory=lambda: [5.4, 4.8])
    logf0_std: list[float] = field(default_factory=lambda: [0.2, 0.2])
    energy_mean: float = -4.0
    energy_std: float = 2.0


def sequence_mask(lengths: torch.Tensor, max_len: int | None = None) -> torch.Tensor:
    max_len = int(max_len if max_len is not None else lengths.max())
    return torch.arange(max_len, device=lengths.device)[None, :] < lengths[:, None]


class SinusoidalPosition(nn.Module):
    def __init__(self, d: int) -> None:
        super().__init__()
        inv = 1.0 / (10000 ** (torch.arange(0, d, 2).float() / d))
        self.register_buffer("inv_freq", inv, persistent=False)

    def forward(self, T: int, device: torch.device) -> torch.Tensor:
        pos = torch.arange(T, device=device).float()
        s = pos[:, None] * self.inv_freq[None]
        return torch.cat([s.sin(), s.cos()], dim=-1)


class SelfAttention(nn.Module):
    """Multi-head self-attention, numerically equivalent to ``nn.MultiheadAttention``
    (same parameter names, so checkpoints are interchangeable) but written with
    shape-agnostic reshapes so the traced ONNX graph keeps dynamic sequence lengths."""

    def __init__(self, d: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads, self.dropout = heads, dropout
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d, d))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * d))
        self.out_proj = nn.Linear(d, d)
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.out_proj.bias)

    def forward(self, x: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        B, d = x.shape[0], x.shape[2]
        dh = d // self.heads
        qkv = F.linear(x, self.in_proj_weight, self.in_proj_bias).reshape(B, -1, 3, self.heads, dh)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)  # (B, h, T, dh)
        attn_mask = (~key_padding_mask)[:, None, None, :]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask,
                                           dropout_p=self.dropout if self.training else 0.0)
        return self.out_proj(o.transpose(1, 2).reshape(B, -1, d))


class FFTBlock(nn.Module):
    """Self-attention + 1-D convolutional feed-forward (FastSpeech FFT block)."""

    def __init__(self, d: int, heads: int, ffn: int, kernel: int, dropout: float) -> None:
        super().__init__()
        self.attn = SelfAttention(d, heads, dropout)
        self.norm1 = nn.LayerNorm(d)
        self.conv1 = nn.Conv1d(d, ffn, kernel, padding=kernel // 2)
        self.conv2 = nn.Conv1d(ffn, d, 1)
        self.norm2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """x (B,T,d); mask (B,T) True = valid."""
        a = self.attn(x, key_padding_mask=~mask)
        x = self.norm1(x + self.drop(a))
        y = x.masked_fill(~mask[..., None], 0.0).transpose(1, 2)
        y = self.conv2(F.relu(self.conv1(y))).transpose(1, 2)
        x = self.norm2(x + self.drop(y))
        return x.masked_fill(~mask[..., None], 0.0)


class FFTStack(nn.Module):
    def __init__(self, cfg: AcousticConfig, n_layers: int) -> None:
        super().__init__()
        self.pos = SinusoidalPosition(cfg.d_model)
        self.pos_scale = nn.Parameter(torch.ones(1))
        self.layers = nn.ModuleList(
            FFTBlock(cfg.d_model, cfg.n_heads, cfg.ffn_dim, cfg.ffn_kernel, cfg.dropout) for _ in range(n_layers)
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = x + self.pos_scale * self.pos(x.shape[1], x.device)[None]
        for layer in self.layers:
            x = layer(x, mask)
        return x


class VariancePredictor(nn.Module):
    def __init__(self, d_in: int, d: int, kernel: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(d_in, d, kernel, padding=kernel // 2)
        self.norm1 = nn.LayerNorm(d)
        self.conv2 = nn.Conv1d(d, d, kernel, padding=kernel // 2)
        self.norm2 = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(d, 1)

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        y = F.relu(self.conv1(x.transpose(1, 2))).transpose(1, 2)
        y = self.drop(self.norm1(y))
        y = F.relu(self.conv2(y.transpose(1, 2))).transpose(1, 2)
        y = self.drop(self.norm2(y))
        return self.out(y).squeeze(-1).masked_fill(~mask, 0.0)


def average_by_duration(values: torch.Tensor, hard: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """Token-level mean of frame values. values/valid (B,Tm); hard (B,Tm,Tt) -> (B,Tt)."""
    w = hard * valid[..., None].float()
    s = torch.einsum("bm,bmt->bt", values * valid.float(), w)
    n = w.sum(1)
    return torch.where(n > 0, s / n.clamp(min=1), torch.zeros_like(s))


class NawaAcoustic(nn.Module):
    def __init__(self, cfg: AcousticConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.embed = nn.Embedding(cfg.vocab_size, d, padding_idx=0)
        self.speaker = nn.Embedding(cfg.n_speakers, d) if cfg.use_speaker else None
        self.encoder = FFTStack(cfg, cfg.enc_layers)
        self.duration = VariancePredictor(d, cfg.predictor_dim, cfg.predictor_kernel, cfg.dropout)
        if cfg.use_variance:
            self.pitch = VariancePredictor(d, cfg.predictor_dim, cfg.predictor_kernel, cfg.dropout)
            self.energy = VariancePredictor(d, cfg.predictor_dim, cfg.predictor_kernel, cfg.dropout)
            self.pitch_embed = nn.Conv1d(1, d, 3, padding=1)
            self.energy_embed = nn.Conv1d(1, d, 3, padding=1)
        self.decoder = FFTStack(cfg, cfg.dec_layers)
        self.proj = nn.Linear(d, cfg.n_mels)
        self.aligner = AlignmentEncoder(d, cfg.n_mels)  # training-time only
        self.register_buffer("logf0_mean", torch.tensor(cfg.logf0_mean), persistent=False)
        self.register_buffer("logf0_std", torch.tensor(cfg.logf0_std), persistent=False)

    # ------------------------------------------------------------------ helpers
    def inference_parameters(self) -> int:
        return sum(p.numel() for n, p in self.named_parameters() if not n.startswith("aligner."))

    def _spk(self, speaker: torch.Tensor) -> torch.Tensor | float:
        return self.speaker(speaker)[:, None, :] if self.speaker is not None else 0.0

    def normalise_f0(self, f0: torch.Tensor, speaker: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        voiced = f0 > 0
        lf = torch.log(f0.clamp(min=1.0))
        z = (lf - self.logf0_mean[speaker][:, None]) / self.logf0_std[speaker][:, None]
        return z.masked_fill(~voiced, 0.0), voiced

    def frame_energy(self, mel: torch.Tensor) -> torch.Tensor:
        return (mel.mean(1) - self.cfg.energy_mean) / self.cfg.energy_std

    def _add_variance(self, h: torch.Tensor, pitch: torch.Tensor, energy: torch.Tensor) -> torch.Tensor:
        return h + self.pitch_embed(pitch[:, None]).transpose(1, 2) + self.energy_embed(energy[:, None]).transpose(1, 2)

    # ------------------------------------------------------------------ training
    def forward(self, batch: dict, bin_weight: float = 0.0) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        tokens, tlen, mel, mlen = batch["tokens"], batch["token_lens"], batch["mel"], batch["mel_lens"]
        speaker = batch["speaker"]
        tmask, mmask = sequence_mask(tlen, tokens.shape[1]), sequence_mask(mlen, mel.shape[2])
        x = self.embed(tokens)
        with torch.autocast(device_type=mel.device.type, enabled=False):
            prior = batch.get("prior")
            if prior is None:
                prior = beta_binomial_prior_torch(tlen, mlen, mel.shape[2], tokens.shape[1])
            soft, logprob = self.aligner(mel.float(), x.float().transpose(1, 2), tmask, prior.float())
            hard = hard_alignment(soft, tlen, mlen)
            l_align = forward_sum_loss(logprob, tlen, mlen)
            l_bin = bin_loss(hard, soft) if bin_weight > 0 else soft.new_zeros(())
        dur = hard[:, 0].sum(1)  # (B, Tt)

        h = self.encoder(x + self._spk(speaker), tmask)
        log_dur_pred = self.duration(h, tmask)
        losses = {"align": l_align, "bin": l_bin}
        losses["dur"] = F.mse_loss(log_dur_pred[tmask], torch.log1p(dur[tmask]))
        if self.cfg.use_variance:
            f0n, voiced = self.normalise_f0(batch["f0"], speaker)
            pitch_t = average_by_duration(f0n, hard[:, 0], voiced & mmask)
            energy_t = average_by_duration(self.frame_energy(mel), hard[:, 0], mmask)
            pitch_p, energy_p = self.pitch(h, tmask), self.energy(h, tmask)
            losses["pitch"] = F.mse_loss(pitch_p[tmask], pitch_t[tmask])
            losses["energy"] = F.mse_loss(energy_p[tmask], energy_t[tmask])
            h = self._add_variance(h, pitch_t, energy_t)
        frames = torch.bmm(hard[:, 0].to(h.dtype), h)  # length regulation with hard alignment
        y = self.decoder(frames + self._spk(speaker), mmask)
        mel_pred = self.proj(y).transpose(1, 2)
        m = mmask[:, None, :].expand_as(mel)
        losses["mel"] = F.l1_loss(mel_pred[m], mel[m])
        total = losses["mel"] + losses["dur"] + losses["align"] + bin_weight * losses["bin"]
        if self.cfg.use_variance:
            total = total + losses["pitch"] + 0.5 * losses["energy"]
        return total, {**losses, "mel_pred": mel_pred.detach(), "durations": dur.detach()}

    # ------------------------------------------------------------------ inference
    def infer(self, tokens: torch.Tensor, speaker: torch.Tensor, pace: float | torch.Tensor = 1.0,
              durations: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Batch-1 free-running synthesis. tokens (1, Tt) -> mel (1, n_mels, Tm), durations (1, Tt)."""
        tmask = torch.ones_like(tokens, dtype=torch.bool)
        h = self.encoder(self.embed(tokens) + self._spk(speaker), tmask)
        if durations is None:
            log_d = self.duration(h, tmask)
            durations = torch.clamp(torch.round((torch.exp(log_d) - 1.0) / pace), min=0.0)
            durations = torch.where(durations.sum() > 0, durations, torch.ones_like(durations))
        if self.cfg.use_variance:
            h = self._add_variance(h, self.pitch(h, tmask), self.energy(h, tmask))
        frames = length_regulate(h, durations[0])
        T = frames.shape[1]
        y = self.decoder(frames + self._spk(speaker), torch.ones(1, T, dtype=torch.bool, device=h.device))
        return self.proj(y).transpose(1, 2), durations


def length_regulate(h: torch.Tensor, durations: torch.Tensor) -> torch.Tensor:
    """ONNX-friendly expansion of h (1,Tt,d) by integer-valued durations (Tt,)."""
    cum = torch.cumsum(durations.long(), dim=0)
    total = cum[-1]
    t = torch.arange(total, device=h.device)
    idx = (t[:, None] >= cum[None, :]).long().sum(dim=1)
    return h[:, idx]


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


def describe_parameters(model: NawaAcoustic) -> dict[str, int]:
    groups: dict[str, int] = {}
    for name, p in model.named_parameters():
        head = name.split(".")[0]
        groups[head] = groups.get(head, 0) + p.numel()
    return groups

