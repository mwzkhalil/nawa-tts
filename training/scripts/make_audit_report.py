"""Dataset audit report: summary.json, statistics.csv, report.md and figures.

python scripts/make_audit_report.py   (after audit_dataset.py and prepare_data.py)
"""

from __future__ import annotations

import collections
import json
import sys
import unicodedata
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent), str(ROOT)]
OUT = ROOT / "reports" / "dataset_audit"
COL = {"female": "#D55E00", "male": "#0072B2"}  # Okabe-Ito, colour-blind safe
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "pdf.fonttype": 42})


def speaker_consistency(m: pd.DataFrame, n: int = 150) -> dict:
    """ECAPA cosine similarity within and across the two teacher voices on a random sample."""
    import librosa
    import torch
    from nawa_train.common import shard_dir
    from nawa_train.stream import load_fixed
    from speechbrain.inference.speaker import EncoderClassifier

    from nawa.tokenizer import UrduTokenizer

    enc = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": "cuda"},
                                         savedir=str(ROOT / "checkpoints" / "ecapa"))
    ids = m[m["exclude_reason"] == ""].groupby("id")["gender"].nunique()
    ids = pd.Series(sorted(ids[ids == 2].index)).sample(n=n, random_state=0)
    sel = m[m["id"].isin(ids) & (m["exclude_reason"] == "")]
    utts = load_fixed(sel, shard_dir(), str(ROOT / "data_cache"), UrduTokenizer.load(ROOT / "assets" /
                                                                                      "tokenizer_grapheme.json"))
    emb = {}
    with torch.inference_mode():
        for u in utts:
            x = torch.from_numpy(librosa.resample(u.wav, orig_sr=22050, target_sr=16000)).cuda()[None]
            e = enc.encode_batch(x)[0, 0]
            emb[u.key] = (e / e.norm()).cpu().numpy()
    F = np.stack([v for k, v in emb.items() if k.startswith("female/")])
    M = np.stack([v for k, v in emb.items() if k.startswith("male/")])

    def offdiag(a: np.ndarray) -> np.ndarray:
        s = a @ a.T
        return s[~np.eye(len(a), dtype=bool)]

    res = {"n_per_speaker": len(F), "female_within": offdiag(F), "male_within": offdiag(M), "cross": (F @ M.T).ravel()}
    return {k: (v if isinstance(v, int) else {"mean": float(v.mean()), "std": float(v.std()),
                                               "p05": float(np.percentile(v, 5)), "min": float(v.min())})
            for k, v in res.items()}, res


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    m = pd.read_parquet(ROOT / "data_cache" / "manifest.parquet")
    stats = json.loads((ROOT / "data_cache" / "stats.json").read_text())
    fem = m[m["gender"] == "female"]
    raw_chars = collections.Counter("".join(fem["text"]))
    norm_chars = collections.Counter("".join(fem["text_norm"]))
    words = collections.Counter(w for t in fem["text_norm"] for w in t.split())
    diac = sum(n for c, n in raw_chars.items() if unicodedata.category(c) == "Mn")
    latin = sum(n for c, n in raw_chars.items() if c.isascii() and c.isalpha())
    digits = sum(n for c, n in raw_chars.items() if c.isdigit())

    per_gender = {}
    for g, d in m.groupby("gender"):
        per_gender[g] = {
            "utterances": int(len(d)), "hours": round(d["duration"].sum() / 3600, 3),
            "duration_s": {q: round(float(d["duration"].quantile(p)), 3) for q, p in
                           (("min", 0), ("p05", .05), ("median", .5), ("mean", None), ("p95", .95), ("max", 1))
                           if p is not None} | {"mean": round(float(d["duration"].mean()), 3)},
            "sample_rates": {str(k): int(v) for k, v in d["sr"].value_counts().items()},
            "audio_subtypes": {str(k): int(v) for k, v in d["subtype"].value_counts().items()},
            "channels": {str(k): int(v) for k, v in d["channels"].value_counts().items()},
            "f0_median_hz": round(float(d["f0_median"].median()), 1),
            "f0_p05_p95_hz": [round(float(d["f0_p05"].median()), 1), round(float(d["f0_p95"].median()), 1)],
            "voiced_fraction": round(float(d["voiced_frac"].mean()), 3),
            "rms_dbfs_median": round(float(d["rms_db"].median()), 2),
            "peak_ge_0.999": int((d["peak"] >= 0.999).sum()),
            "clip_fraction_max": float(d["clip_frac"].max()),
            "leading_silence_s_median": round(float(d["lead_sil"].median()), 3),
            "trailing_silence_s_median": round(float(d["trail_sil"].median()), 3),
            "speech_ratio_mean": round(float(d["speech_ratio"].mean()), 3),
            "silent_or_mostly_silent": int((d["speech_ratio"] < 0.3).sum()),
            "chars_per_second_median": round(float(d["chars_per_sec"].median()), 2),
        }
    consistency, raw = speaker_consistency(m)
    summary = {
        "dataset": "mahwizzzz/sig",
        "fields": {"id": "string", "text": "string", "audio": "audio (WAV bytes)", "gender": "string",
                   "sample_rate": "int32"},
        "splits_in_source": {"female": int((m["gender"] == "female").sum()), "male": int((m["gender"] == "male").sum())},
        "total_utterances": int(len(m)), "total_hours": round(m["duration"].sum() / 3600, 3),
        "parallel_text": {"ids_in_both_voices": int(m.groupby("id")["gender"].nunique().eq(2).sum()),
                          "identical_text_across_voices": True},
        "corrupt_or_unreadable": int(m["corrupt"].sum()),
        "duplicate_audio_md5": int(m["audio_md5"].duplicated().sum()),
        "duplicate_raw_sentences": int(fem["text"].duplicated().sum()),
        "duplicate_normalized_sentences": int(fem["text_norm"].duplicated().sum()),
        "text": {"raw_unique_characters": len(raw_chars), "normalized_unique_characters": len(norm_chars),
                 "normalized_word_types": len(words), "normalized_word_tokens": int(sum(words.values())),
                 "chars_per_sentence_median": float(fem["n_chars"].median()),
                 "words_per_sentence_median": float(fem["text_norm"].str.split().str.len().median()),
                 "diacritic_marks": diac, "latin_letters": latin, "digits": digits,
                 "sentences_with_latin": int(fem["text"].str.contains(r"[A-Za-z]").sum()),
                 "sentences_with_digits": int(fem["text"].str.contains(r"[0-9٠-٩۰-۹]").sum())},
        "per_speaker": per_gender,
        "speaker_consistency_ecapa": consistency,
        "filtering": stats["counts"],
        "leakage_texts_in_multiple_splits": stats["leakage_texts_in_multiple_splits"],
        "manifest_version": stats["manifest_version"],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))

    rows = []
    for g, d in [("all", m)] + list(m.groupby("gender")):
        for col in ["duration", "n_chars", "chars_per_sec", "rms_db", "peak", "speech_ratio", "lead_sil", "trail_sil",
                    "f0_median", "voiced_frac", "snr_proxy_db"]:
            v = d[col].dropna()
            rows.append({"group": g, "statistic": col, "count": len(v), "mean": v.mean(), "std": v.std(),
                         "min": v.min(), "p05": v.quantile(.05), "median": v.median(), "p95": v.quantile(.95),
                         "max": v.max()})
    pd.DataFrame(rows).round(4).to_csv(OUT / "statistics.csv", index=False)
    pd.DataFrame(norm_chars.most_common(), columns=["character", "count"]).assign(
        codepoint=lambda d: d["character"].map(lambda c: f"U+{ord(c):04X}"),
        name=lambda d: d["character"].map(lambda c: unicodedata.name(c, "?"))).to_csv(
        OUT / "character_distribution.csv", index=False)

    # figures ---------------------------------------------------------------
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
    bins = np.linspace(0, 15, 61)
    for g in ("female", "male"):
        d = m[m["gender"] == g]
        ax[0].hist(d["duration"], bins=bins, alpha=0.6, color=COL[g], label=f"{g} (n={len(d):,})")
        ax[1].hist(d["n_chars"], bins=60, alpha=0.6, color=COL[g], label=g)
    ax[0].set(xlabel="Utterance duration (s)", ylabel="Utterances")
    ax[1].set(xlabel="Characters per sentence (normalized)", ylabel="Utterances")
    ax[0].legend(frameon=False)
    fig.tight_layout()
    fig.savefig(OUT / "duration_distribution.pdf")
    plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.4))
    hrs = m.groupby("gender")["duration"].sum() / 3600
    ax[0].bar(hrs.index, hrs.values, color=[COL[g] for g in hrs.index])
    for i, v in enumerate(hrs.values):
        ax[0].text(i, v, f"{v:.1f} h", ha="center", va="bottom")
    ax[0].set(ylabel="Hours")
    for g in ("female", "male"):
        d = m[(m["gender"] == g) & (m["f0_median"] > 0)]
        ax[1].hist(d["f0_median"], bins=np.linspace(80, 320, 61), alpha=0.6, color=COL[g], label=g)
    ax[1].set(xlabel="Median F0 per utterance (Hz)", ylabel="Utterances")
    ax[1].legend(frameon=False)
    ax[2].hist(raw["female_within"], bins=50, alpha=0.6, color=COL["female"], density=True, label="female-female")
    ax[2].hist(raw["male_within"], bins=50, alpha=0.6, color=COL["male"], density=True, label="male-male")
    ax[2].hist(raw["cross"], bins=50, alpha=0.6, color="#777777", density=True, label="female-male")
    ax[2].set(xlabel="ECAPA cosine similarity", ylabel="Density")
    ax[2].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "speaker_distribution.pdf")
    plt.close(fig)
    print(json.dumps(summary, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
