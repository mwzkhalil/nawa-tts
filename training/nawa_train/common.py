"""Shared training utilities: data access, checkpointing, logging, LR schedules."""

from __future__ import annotations

import glob
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from nawa.tokenizer import UrduTokenizer

ROOT = Path(__file__).resolve().parents[1]


def shard_dir() -> str:
    from huggingface_hub import snapshot_download

    root = snapshot_download("mahwizzzz/sig", repo_type="dataset", allow_patterns=["data/*.parquet"])
    return os.path.join(root, "data")


def load_manifest(data_dir: str) -> pd.DataFrame:
    df = pd.read_parquet(os.path.join(data_dir, "manifest.parquet"))
    return df[df["exclude_reason"] == ""].reset_index(drop=True)


def load_stats(data_dir: str) -> dict[str, Any]:
    return json.loads(Path(data_dir, "stats.json").read_text())


def load_tokenizer(strategy: str) -> UrduTokenizer:
    return UrduTokenizer.load(ROOT / "assets" / f"tokenizer_{strategy}.json")


def cosine_lr(step: int, base: float, warmup: int, total: int, floor: float = 0.05) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    p = min(1.0, (step - warmup) / max(1, total - warmup))
    return base * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * p)))


class JsonlLogger:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")  # noqa: SIM115
        self.t0 = time.time()

    def log(self, **kw: Any) -> None:
        kw["wall"] = round(time.time() - self.t0, 1)
        self.f.write(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in kw.items()}) + "\n")
        self.f.flush()


def save_checkpoint(path: Path, **state: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def latest_checkpoint(exp_dir: Path) -> Path | None:
    p = exp_dir / "last.pt"
    return p if p.exists() else None


def to_device(batch: dict, device: torch.device) -> dict:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def list_files(pattern: str) -> list[str]:
    return sorted(glob.glob(pattern))
