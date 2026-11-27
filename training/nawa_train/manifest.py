"""Manifest construction: quality filters and leakage-free deterministic splits."""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class FilterConfig:
    min_duration: float = 0.8
    max_duration: float = 15.0
    min_speech_ratio: float = 0.3
    max_clip_frac: float = 0.001
    min_chars_per_sec: float = 4.0
    max_chars_per_sec: float = 25.0
    val_per_mille: int = 10
    test_per_mille: int = 10


def text_split(text_norm: str, cfg: FilterConfig) -> str:
    """Split assignment is a pure function of the normalized text.

    Parallel male/female renditions and duplicate sentences therefore always land
    in the same partition, which rules out text leakage across splits.
    """
    h = int(hashlib.sha1(text_norm.encode("utf-8")).hexdigest(), 16) % 1000
    if h < cfg.test_per_mille:
        return "test"
    if h < cfg.test_per_mille + cfg.val_per_mille:
        return "val"
    return "train"


def apply_filters(meta: pd.DataFrame, cfg: FilterConfig) -> pd.DataFrame:
    df = meta.copy()
    df["n_chars"] = df["text_norm"].str.replace(" ", "", regex=False).str.len()
    df["chars_per_sec"] = df["n_chars"] / df["duration"].clip(lower=1e-3)
    reasons = pd.Series("", index=df.index)

    def flag(mask: pd.Series, name: str) -> None:
        reasons[mask & (reasons == "")] = name

    flag(df["corrupt"].fillna(True).astype(bool), "corrupt")
    flag(df["text_norm"].str.len() == 0, "empty_text")
    flag(df["duration"] < cfg.min_duration, "too_short")
    flag(df["duration"] > cfg.max_duration, "too_long")
    flag(df["speech_ratio"] < cfg.min_speech_ratio, "mostly_silent")
    flag(df["clip_frac"] > cfg.max_clip_frac, "clipped")
    flag(df["chars_per_sec"] < cfg.min_chars_per_sec, "rate_too_slow")
    flag(df["chars_per_sec"] > cfg.max_chars_per_sec, "rate_too_fast")
    df["exclude_reason"] = reasons
    df["split"] = [text_split(t, cfg) for t in df["text_norm"]]
    return df


def f0_stats(f0_concat: np.ndarray, index: pd.DataFrame, keys: pd.Series) -> dict[str, float]:
    sel = index.set_index("key").loc[keys]
    vals = np.concatenate([f0_concat[o : o + n] for o, n in zip(sel["offset"], sel["length"], strict=True)]).astype(np.float32)
    v = vals[vals > 0]
    lf = np.log(v)
    return {"logf0_mean": float(lf.mean()), "logf0_std": float(lf.std()), "f0_median_hz": float(np.median(v)),
            "voiced_frac": float((vals > 0).mean())}


def config_dict(cfg: FilterConfig) -> dict:
    return asdict(cfg)
