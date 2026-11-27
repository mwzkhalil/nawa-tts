"""Build the versioned training manifest, tokenizers and normalisation statistics.

Reads data_cache/meta.parquet (from audit_dataset.py) and writes
data_cache/manifest.parquet, data_cache/stats.json, assets/tokenizer_*.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent), str(ROOT)]
from nawa_train.common import shard_dir  # noqa: E402
from nawa_train.manifest import FilterConfig, apply_filters, config_dict, f0_stats  # noqa: E402
from nawa_train.stream import F0Store, read_unit  # noqa: E402

from nawa.model.audio import LogMel  # noqa: E402
from nawa.normalize import NormalizerConfig  # noqa: E402
from nawa.tokenizer import UrduTokenizer  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_cache")
    args = ap.parse_args()
    data = ROOT / args.data
    cfg = FilterConfig()
    meta = pd.read_parquet(data / "meta.parquet")
    df = apply_filters(meta, cfg)
    # Content the frontend cannot represent faithfully: Latin script and digits whose
    # spoken form chosen by the teacher is unknown. Kept out of training and evaluation.
    latin = df["text"].str.contains(r"[A-Za-z]", regex=True)
    digits = df["text"].str.contains(r"[0-9٠-٩۰-۹]", regex=True)
    trunc = df["duration"] >= cfg.max_duration - 0.05
    for mask, name in ((latin, "latin_script"), (digits, "digits"), (trunc, "possibly_truncated")):
        df.loc[mask & (df["exclude_reason"] == ""), "exclude_reason"] = name
    df["key"] = df["gender"] + "/" + df["id"]

    keep = df[df["exclude_reason"] == ""]
    train_texts = keep[(keep["split"] == "train") & (keep["gender"] == "female")]["text_norm"].tolist()
    for strategy in ("grapheme", "aspirate"):
        tok = UrduTokenizer.build(train_texts, strategy, min_count=3)
        tok.save(ROOT / "assets" / f"tokenizer_{strategy}.json")
        print(strategy, "vocab", len(tok))

    f0_arr = np.load(data / "f0" / "f0_concat.npy", mmap_mode="r")
    f0_idx = pd.read_parquet(data / "f0" / "f0_index.parquet")
    stats: dict = {"f0": {}}
    for g in ("female", "male"):
        keys = keep[(keep["split"] == "train") & (keep["gender"] == g)]["key"]
        stats["f0"][g] = f0_stats(f0_arr, f0_idx, keys.sample(n=min(4000, len(keys)), random_state=0))

    # energy statistics (mean log-mel per frame) from a sample of training row groups
    rng = random.Random(0)
    shards = shard_dir()
    tok = UrduTokenizer.load(ROOT / "assets" / "tokenizer_grapheme.json")
    f0store = F0Store(str(data))
    mel_fn = LogMel()
    tr = keep[keep["split"] == "train"]
    groups = list(tr.groupby(["file", "rg"]))
    vals = []
    for (fname, rg), g in rng.sample(groups, 6):
        rows = {int(r.row): (r.key, 0, r.text_norm) for r in g.itertuples()}
        for u in read_unit(str(Path(shards) / fname), int(rg), rows, tok, f0store)[:80]:
            vals.append(mel_fn(torch.from_numpy(u.wav)).mean(0).numpy())
    e = np.concatenate(vals)
    stats["energy"] = {"mean": float(e.mean()), "std": float(e.std())}

    df = df.drop(columns=["error"], errors="ignore")
    df.to_parquet(data / "manifest.parquet", index=False)
    digest = hashlib.sha1(pd.util.hash_pandas_object(df[["key", "split", "exclude_reason", "text_norm"]]).values
                          .tobytes()).hexdigest()[:12]
    stats["manifest_version"] = digest
    stats["filter_config"] = config_dict(cfg)
    stats["normalizer_config"] = NormalizerConfig().__dict__
    stats["counts"] = {
        "total": int(len(df)), "kept": int(len(keep)),
        "excluded": df[df["exclude_reason"] != ""]["exclude_reason"].value_counts().to_dict(),
        "by_split_gender": {f"{s}/{g}": int(n) for (s, g), n in keep.groupby(["split", "gender"]).size().items()},
        "hours_by_split_gender": {f"{s}/{g}": round(float(h) / 3600, 3)
                                  for (s, g), h in keep.groupby(["split", "gender"])["duration"].sum().items()},
    }
    # leakage check: no normalized text may occur in more than one split
    per_text = keep.groupby("text_norm")["split"].nunique()
    stats["leakage_texts_in_multiple_splits"] = int((per_text > 1).sum())
    (data / "stats.json").write_text(json.dumps(stats, indent=1, ensure_ascii=False))
    print(json.dumps(stats, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
