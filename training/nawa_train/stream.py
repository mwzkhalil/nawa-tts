"""Streaming datasets that read audio directly from the Hugging Face parquet cache.

The corpus (~115 h of 16-bit PCM) is larger than the free disk on the training
host, so no waveform or mel cache is materialised. Each worker repeatedly loads
one random female and one random male parquet row group, decodes the selected
rows, and emits length-bucketed batches.
"""

from __future__ import annotations

import io
import math
import os
import random
from collections.abc import Iterator
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch
from scipy.stats import betabinom
from torch.utils.data import IterableDataset, get_worker_info

from nawa.model.audio import LogMel
from nawa.tokenizer import UrduTokenizer

SPEAKERS = {"female": 0, "male": 1}


@dataclass
class Utterance:
    key: str
    speaker: int
    tokens: np.ndarray
    wav: np.ndarray
    f0: np.ndarray


class F0Store:
    def __init__(self, data_dir: str) -> None:
        self.data_dir = data_dir
        self._arr: np.ndarray | None = None
        idx = pd.read_parquet(os.path.join(data_dir, "f0", "f0_index.parquet"))
        self.index = dict(zip(idx["key"], zip(idx["offset"], idx["length"], strict=True), strict=True))

    def get(self, key: str) -> np.ndarray:
        if self._arr is None:  # lazily memory-map inside each worker
            self._arr = np.load(os.path.join(self.data_dir, "f0", "f0_concat.npy"), mmap_mode="r")
        o, n = self.index[key]
        return np.asarray(self._arr[o : o + n], dtype=np.float32)


def read_unit(path: str, rg: int, rows: dict[int, tuple[str, int, str]], tok: UrduTokenizer,
              f0: F0Store) -> list[Utterance]:
    table = pq.ParquetFile(path).read_row_group(rg, columns=["audio"])
    audio = table.column("audio").to_pylist()
    out = []
    for r, (key, spk, text) in rows.items():
        wav, _ = sf.read(io.BytesIO(audio[r]["bytes"]), dtype="float32")
        out.append(Utterance(key, spk, np.asarray(tok.encode(text), dtype=np.int64), wav, f0.get(key)))
    return out


@lru_cache(maxsize=4096)
def beta_binomial_prior(n_text: int, n_mel: int, scale: float = 1.0) -> np.ndarray:
    """Alignment prior of RAD-TTS / 'One TTS Alignment to Rule Them All'."""
    x = np.arange(0, n_text)[None, :]
    i = np.arange(1, n_mel + 1)[:, None]
    return betabinom(n_text - 1, scale * i, scale * (n_mel + 1 - i)).pmf(x).astype(np.float32)


class _Base(IterableDataset):
    def __init__(self, manifest: pd.DataFrame, shard_dir: str, data_dir: str, tokenizer: UrduTokenizer,
                 seed: int = 0) -> None:
        super().__init__()
        self.shard_dir = shard_dir
        self.tok = tokenizer
        self.f0 = F0Store(data_dir)
        self.seed = seed
        self.units: dict[str, list[tuple[str, int, dict]]] = {"female": [], "male": []}
        for (fname, rg), g in manifest.groupby(["file", "rg"]):
            rows = {int(r.row): (r.key, SPEAKERS[r.gender], r.text_norm) for r in g.itertuples()}
            self.units[g["gender"].iloc[0]].append((os.path.join(shard_dir, fname), int(rg), rows))

    def _rng(self) -> random.Random:
        info = get_worker_info()
        wid = info.id if info else 0
        return random.Random(self.seed * 1000 + wid + int.from_bytes(os.urandom(2), "little"))

    def __iter__(self) -> Iterator[dict]:  # pragma: no cover - overridden
        raise NotImplementedError

    def _load_mixed(self, rng: random.Random) -> list[Utterance]:
        utts: list[Utterance] = []
        for gender in ("female", "male"):
            if self.units[gender]:
                p, rg, rows = rng.choice(self.units[gender])
                utts.extend(read_unit(p, rg, rows, self.tok, self.f0))
        rng.shuffle(utts)
        return utts


class AcousticStream(_Base):
    """Yields dynamic batches for the acoustic model (tokens, mel, f0, prior)."""

    def __init__(self, *args, max_frames: int = 12000, max_batch: int = 48, **kw) -> None:
        super().__init__(*args, **kw)
        self.max_frames = max_frames
        self.max_batch = max_batch

    def __iter__(self) -> Iterator[dict]:
        torch.set_num_threads(1)
        rng = self._rng()
        mel_fn = LogMel()
        while True:
            utts = self._load_mixed(rng)
            utts.sort(key=lambda u: len(u.wav))
            batches, cur = [], []
            for u in utts:
                n = len(u.wav) // mel_fn.cfg.hop_length + 1
                if cur and (len(cur) + 1) * n > self.max_frames or len(cur) >= self.max_batch:
                    batches.append(cur)
                    cur = []
                cur.append(u)
            if cur:
                batches.append(cur)
            rng.shuffle(batches)
            for b in batches:
                yield collate_acoustic(b, mel_fn)


def collate_acoustic(batch: list[Utterance], mel_fn: LogMel, with_prior: bool = False) -> dict:
    hop = mel_fn.cfg.hop_length
    n_mel = [len(u.wav) // hop + 1 for u in batch]
    n_txt = [len(u.tokens) for u in batch]
    B, Tm, Tt = len(batch), max(n_mel), max(n_txt)
    wav = torch.zeros(B, max(len(u.wav) for u in batch))
    tokens = torch.zeros(B, Tt, dtype=torch.long)
    f0 = torch.zeros(B, Tm)
    prior = torch.zeros(B, Tm, Tt) if with_prior else None
    for i, u in enumerate(batch):
        wav[i, : len(u.wav)] = torch.from_numpy(u.wav)
        tokens[i, : n_txt[i]] = torch.from_numpy(u.tokens)
        m = min(n_mel[i], len(u.f0))
        f0[i, :m] = torch.from_numpy(u.f0[:m])
        if prior is not None:
            prior[i, : n_mel[i], : n_txt[i]] = torch.from_numpy(beta_binomial_prior(n_txt[i], n_mel[i]))
    with torch.no_grad():
        mel = mel_fn(wav)[:, :, :Tm]
    for i in range(B):  # zero-padded audio must not leak into padded mel frames
        mel[i, :, n_mel[i]:] = math.log(1e-5)
    out = {
        "keys": [u.key for u in batch],
        "tokens": tokens,
        "token_lens": torch.tensor(n_txt),
        "mel": mel,
        "mel_lens": torch.tensor(n_mel),
        "f0": f0,
        "speaker": torch.tensor([u.speaker for u in batch]),
    }
    if prior is not None:
        out["prior"] = prior
    return out


class VocoderStream(_Base):
    """Yields random fixed-length waveform segments with their log-mels."""

    def __init__(self, *args, segment: int = 16384, batch_size: int = 16, **kw) -> None:
        super().__init__(*args, **kw)
        self.segment = segment
        self.batch_size = batch_size

    def __iter__(self) -> Iterator[dict]:
        torch.set_num_threads(1)
        rng = self._rng()
        mel_fn = LogMel()
        hop = mel_fn.cfg.hop_length
        while True:
            utts = self._load_mixed(rng)
            segs, spk = [], []
            for u in utts:
                for _ in range(max(1, len(u.wav) // (4 * self.segment))):
                    w = u.wav
                    if len(w) <= self.segment:
                        w = np.pad(w, (0, self.segment - len(w) + 1))
                    start = rng.randrange(0, (len(w) - self.segment) // hop + 1) * hop
                    segs.append(w[start : start + self.segment])
                    spk.append(u.speaker)
            order = list(range(len(segs)))
            rng.shuffle(order)
            for i in range(0, len(order) - self.batch_size + 1, self.batch_size):
                idx = order[i : i + self.batch_size]
                wav = torch.from_numpy(np.stack([segs[j] for j in idx]))
                with torch.no_grad():
                    mel = mel_fn(wav)
                yield {"wav": wav, "mel": mel, "speaker": torch.tensor([spk[j] for j in idx])}


def load_fixed(manifest: pd.DataFrame, shard_dir: str, data_dir: str, tokenizer: UrduTokenizer) -> list[Utterance]:
    """Materialise a (small) split such as validation or test in memory."""
    ds = _Base(manifest, shard_dir, data_dir, tokenizer)
    out: list[Utterance] = []
    for gender in ("female", "male"):
        for p, rg, rows in ds.units[gender]:
            out.extend(read_unit(p, rg, rows, tokenizer, ds.f0))
    order = {k: i for i, k in enumerate(manifest["key"])}
    out.sort(key=lambda u: order[u.key])
    return out
