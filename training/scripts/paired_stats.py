"""Paired comparisons on matched utterances with bootstrap CIs and a paired sign-flip permutation test.

Writes evaluation/paired_stats.csv. Each row: system A vs reference B, metric, mean(A-B),
95% bootstrap CI, two-sided permutation p-value (10,000 sign flips), standardised effect size d_z.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "evaluation" / "results"
METRICS = ["cer", "wer", "spk_sim_same", "spk_sim_cross", "utmos", "f0_rmse_cents", "dtw_logmel_l1"]


def comparisons() -> list[tuple[str, str]]:
    sel = json.loads((ROOT / "evaluation" / "selection.json").read_text())["selected"] \
        if (ROOT / "evaluation" / "selection.json").exists() else "E02_nawa_8m"
    pairs = [("E02_nawa_8m", "E00_teacher"), ("E01_nawa_4m", "E00_teacher"), ("E03_nawa_12m", "E00_teacher"),
             ("E01_nawa_4m", "E02_nawa_8m"), ("E03_nawa_12m", "E02_nawa_8m"),
             ("V05_copy", "V04_copy"), ("E02_nawa_8m", "A_spectral_voc"),
             ("E06_no_variance", "E02_nawa_8m"), ("E07_no_speaker", "E02_nawa_8m"),
             ("E08_aspirate_tokens", "E02_nawa_8m"), ("V05b_copy", "V05_copy"),
             (f"{sel}_vocb", sel), ("E09_onnx_fp32", sel), ("E09_onnx_fp16", "E09_onnx_fp32"),
             ("E10_onnx_int8", "E09_onnx_fp32")]
    return pairs


def perm_p(d: np.ndarray, n: int = 10000, seed: int = 0) -> float:
    rng = np.random.default_rng(seed)
    obs = abs(d.mean())
    signs = rng.choice([-1.0, 1.0], size=(n, len(d)))
    null = np.abs((signs * d).mean(1))
    return float((np.sum(null >= obs) + 1) / (n + 1))


def main() -> None:
    rows = []
    for a, b in comparisons():
        pa, pb = RES / a / "per_utt.csv", RES / b / "per_utt.csv"
        if not (pa.exists() and pb.exists()):
            continue
        A, B = pd.read_csv(pa).set_index("key"), pd.read_csv(pb).set_index("key")
        keys = A.index.intersection(B.index)
        for m in METRICS:
            if m not in A or m not in B:
                continue
            d = (A.loc[keys, m] - B.loc[keys, m]).to_numpy(dtype=float)
            d = d[~np.isnan(d)]
            if len(d) < 10:
                continue
            rng = np.random.default_rng(0)
            boots = rng.choice(d, size=(2000, len(d))).mean(1)
            sd = d.std(ddof=1)
            rows.append({"system": a, "reference": b, "metric": m, "n": len(d), "mean_diff": d.mean(),
                         "ci_low": np.percentile(boots, 2.5), "ci_high": np.percentile(boots, 97.5),
                         "p_perm": perm_p(d), "d_z": d.mean() / sd if sd > 0 else float("nan")})
    df = pd.DataFrame(rows)
    out = ROOT / "evaluation"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "paired_stats.csv", index=False, float_format="%.5f")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
