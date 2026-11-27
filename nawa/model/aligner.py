"""Unsupervised monotonic text-to-mel alignment.

Implements the alignment framework of Badlani et al. (2022, "One TTS Alignment
to Rule Them All"): a soft attention between text embeddings and mel frames is
trained with a CTC forward-sum objective under a beta-binomial prior, and hard
durations are extracted with monotonic alignment search (MAS, Kim et al., 2020).
"""

from __future__ import annotations

try:  # numba is only needed for monotonic alignment search during training
    import numba

    _jit, _prange = numba.jit, numba.prange
except ImportError:  # pragma: no cover
    def _jit(*_a, **_k):
        return lambda f: f

    _prange = range
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AlignmentEncoder(nn.Module):
    def __init__(self, n_text: int, n_mel: int = 80, n_att: int = 80, temperature: float = 0.0005) -> None:
        super().__init__()
        self.temperature = temperature
        self.key_proj = nn.Sequential(
            nn.Conv1d(n_text, 2 * n_text, 3, padding=1), nn.ReLU(), nn.Conv1d(2 * n_text, n_att, 1)
        )
        self.query_proj = nn.Sequential(
            nn.Conv1d(n_mel, 2 * n_mel, 3, padding=1), nn.ReLU(), nn.Conv1d(2 * n_mel, n_mel, 1), nn.ReLU(),
            nn.Conv1d(n_mel, n_att, 1),
        )

    def forward(self, queries: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor, prior: torch.Tensor
                ) -> tuple[torch.Tensor, torch.Tensor]:
        """queries (B, n_mel, Tm), keys (B, n_text, Tt), mask (B, Tt) True=valid, prior (B, Tm, Tt).

        Returns soft attention (B, 1, Tm, Tt) and attention log-probabilities.
        """
        k = self.key_proj(keys)
        q = self.query_proj(queries)
        # ||q - k||^2 = ||q||^2 + ||k||^2 - 2 q.k, avoiding a (B, C, Tm, Tt) intermediate
        dist = (q.pow(2).sum(1)[:, :, None] + k.pow(2).sum(1)[:, None, :]
                - 2 * torch.bmm(q.transpose(1, 2), k))[:, None].clamp(min=0)  # (B,1,Tm,Tt)
        logits = -self.temperature * dist
        logprob = F.log_softmax(logits, dim=3) + torch.log(prior[:, None] + 1e-8)
        logprob = logprob.masked_fill(~mask[:, None, None, :], -float("inf"))
        soft = torch.softmax(logprob, dim=3)
        return soft, logprob


def beta_binomial_prior_torch(text_lens: torch.Tensor, mel_lens: torch.Tensor, Tm: int, Tt: int,
                              scale: float = 1.0) -> torch.Tensor:
    """Batched beta-binomial alignment prior (B, Tm, Tt), identical to scipy.stats.betabinom.pmf.

    For mel frame i (1-based) of an utterance with N text tokens and M frames:
    p(k) = C(N-1, k) B(k + a, N-1-k + b) / B(a, b) with a = i, b = M + 1 - i.
    """
    if scale != 1.0:
        raise NotImplementedError("integer lookup assumes scale == 1")
    dev = mel_lens.device
    # every lgamma argument is a positive integer, so a CPU-built table of log-gamma
    # values is exact and avoids runtime-compiled CUDA kernels
    table = torch.lgamma(torch.arange(1, Tm + Tt + 4, dtype=torch.float64)).float().to(dev)

    def lg(x: torch.Tensor) -> torch.Tensor:  # lgamma for integer-valued x >= 1
        return table[(x.round().long() - 1).clamp(min=0, max=table.numel() - 1)]

    n = (text_lens.long() - 1)[:, None, None]
    M = mel_lens.long()[:, None, None]
    i = torch.arange(1, Tm + 1, device=dev)[None, :, None]
    k = torch.arange(Tt, device=dev)[None, None, :]
    a, b = i, (M + 1 - i).clamp(min=1)
    nk = (n - k).clamp(min=0)
    log_pmf = (lg(n + 1) - lg(k + 1) - lg(nk + 1) + lg(k + a) + lg(nk + b) - lg(n + a + b)
               - (lg(a) + lg(b) - lg(a + b)))
    valid = (k <= n) & (i <= M)
    return torch.where(valid, log_pmf.exp(), torch.zeros_like(log_pmf))


def forward_sum_loss(attn_logprob: torch.Tensor, text_lens: torch.Tensor, mel_lens: torch.Tensor,
                     blank_logprob: float = -1.0) -> torch.Tensor:
    lp = F.pad(attn_logprob[:, 0], (1, 0), value=blank_logprob)  # (B, Tm, Tt+1), blank at index 0
    lp = lp.masked_fill(torch.isinf(lp), -1e4)
    lp = F.log_softmax(lp, dim=-1).permute(1, 0, 2)  # (Tm, B, C)
    B, Tt = attn_logprob.shape[0], attn_logprob.shape[-1]
    target = torch.arange(1, Tt + 1, device=lp.device)[None].expand(B, Tt)
    return F.ctc_loss(lp, target, input_lengths=mel_lens, target_lengths=text_lens, zero_infinity=True)


def bin_loss(hard: torch.Tensor, soft: torch.Tensor) -> torch.Tensor:
    log_sum = torch.log(torch.clamp(soft[hard == 1], min=1e-12)).sum()
    return -log_sum / hard.sum()


@_jit(nopython=True, nogil=True)
def _mas(log_attn: np.ndarray) -> np.ndarray:
    Tm, Tt = log_attn.shape
    opt = np.zeros_like(log_attn)
    v = np.full((Tm, Tt), -np.inf)
    v[0, 0] = log_attn[0, 0]
    for i in range(1, Tm):
        for j in range(min(i + 1, Tt)):
            stay = v[i - 1, j]
            move = v[i - 1, j - 1] if j > 0 else -np.inf
            v[i, j] = max(stay, move) + log_attn[i, j]
    j = Tt - 1
    for i in range(Tm - 1, -1, -1):
        opt[i, j] = 1
        if j > 0 and (i == j or v[i - 1, j - 1] > v[i - 1, j]):
            j -= 1
    return opt


@_jit(nopython=True, parallel=True)
def _mas_batch(log_attn: np.ndarray, text_lens: np.ndarray, mel_lens: np.ndarray) -> np.ndarray:
    out = np.zeros_like(log_attn)
    for b in _prange(log_attn.shape[0]):
        out[b, : mel_lens[b], : text_lens[b]] = _mas(log_attn[b, : mel_lens[b], : text_lens[b]])
    return out


@torch.no_grad()
def hard_alignment(soft: torch.Tensor, text_lens: torch.Tensor, mel_lens: torch.Tensor) -> torch.Tensor:
    """MAS over log soft attention. soft (B,1,Tm,Tt) -> hard (B,1,Tm,Tt)."""
    la = torch.log(soft[:, 0].float().clamp(min=1e-12)).cpu().numpy().astype(np.float64)
    hard = _mas_batch(la, text_lens.cpu().numpy().astype(np.int64), mel_lens.cpu().numpy().astype(np.int64))
    return torch.from_numpy(hard).to(soft.device, soft.dtype)[:, None]
