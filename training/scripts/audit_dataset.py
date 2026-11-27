"""One pass over every parquet row group of mahwizzzz/sig.

For each utterance it records audio statistics used by the dataset audit and
extracts a frame-level F0 contour aligned with the mel frames used in training
(hop 256 at 22.05 kHz, centred frames). Audio stays in the Hugging Face parquet
cache; only metadata and F0 are written.

Usage: python scripts/audit_dataset.py --out data_cache --workers 10
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import io
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import parselmouth
import pyarrow.parquet as pq
import soundfile as sf

sys.path[:0] = [str(Path(__file__).resolve().parents[2]), str(Path(__file__).resolve().parents[1])]
from nawa.normalize import UrduNormalizer  # noqa: E402

HOP, WIN, SR = 256, 1024, 22050
F0_RANGE = {"female": (100.0, 600.0), "male": (60.0, 400.0)}


def find_shards() -> list[str]:
    from huggingface_hub import snapshot_download

    root = snapshot_download("mahwizzzz/sig", repo_type="dataset", allow_patterns=["data/*.parquet", "README.md"])
    return sorted(glob.glob(os.path.join(root, "data", "*.parquet")))


def frame_energy_db(x: np.ndarray) -> np.ndarray:
    pad = np.pad(x, (WIN // 2, WIN // 2))
    n = 1 + (len(pad) - WIN) // HOP
    idx = np.arange(WIN)[None, :] + HOP * np.arange(n)[:, None]
    e = np.sqrt(np.mean(pad[idx] ** 2, axis=1) + 1e-12)
    return 20 * np.log10(e + 1e-9)


def extract_f0(x: np.ndarray, sr: int, gender: str, n_frames: int) -> np.ndarray:
    lo, hi = F0_RANGE.get(gender, (65.0, 600.0))
    snd = parselmouth.Sound(x.astype(np.float64), sampling_frequency=sr)
    pitch = snd.to_pitch_ac(time_step=HOP / sr, pitch_floor=lo, pitch_ceiling=hi)
    vals = pitch.selected_array["frequency"]
    xs = pitch.xs()
    t = np.arange(n_frames) * HOP / sr
    idx = np.clip(np.round((t - xs[0]) / pitch.time_step).astype(int), 0, len(vals) - 1)
    f0 = vals[idx]
    f0[(t < xs[0] - pitch.time_step) | (t > xs[-1] + pitch.time_step)] = 0.0
    return f0.astype(np.float32)


def process_unit(args: tuple[str, int, str]) -> tuple[list[dict], dict[str, np.ndarray]]:
    path, rg, out_dir = args
    norm = UrduNormalizer()
    table = pq.ParquetFile(path).read_row_group(rg)
    rows, f0s = [], {}
    for row_idx, r in enumerate(table.to_pylist()):
        rec = {"id": r["id"], "gender": r["gender"], "file": os.path.basename(path), "rg": rg, "row": row_idx,
               "text": r["text"], "sample_rate_field": r["sample_rate"]}
        raw = r["audio"]["bytes"] if r["audio"] else None
        try:
            if raw is None:
                raise ValueError("missing audio bytes")
            info = sf.info(io.BytesIO(raw))
            x, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
            if x.ndim > 1:
                x = x.mean(axis=1)
            rec.update(sr=sr, channels=info.channels, subtype=info.subtype, n_samples=len(x),
                       duration=len(x) / sr, audio_md5=hashlib.md5(raw).hexdigest(), corrupt=False)
            if len(x) < sr * 0.2 or not np.isfinite(x).all():
                raise ValueError("too short or non-finite")
            peak = float(np.abs(x).max())
            e = frame_energy_db(x)
            active = e > (e.max() - 40.0)
            nz = np.flatnonzero(active)
            n_frames = len(x) // HOP + 1
            f0 = extract_f0(x, sr, r["gender"], n_frames)
            voiced = f0 > 0
            rec.update(
                peak=peak,
                clip_frac=float(np.mean(np.abs(x) >= 0.999)),
                rms_db=float(20 * np.log10(np.sqrt(np.mean(x**2)) + 1e-9)),
                lead_sil=float(nz[0] * HOP / sr) if len(nz) else rec["duration"],
                trail_sil=float((len(e) - 1 - nz[-1]) * HOP / sr) if len(nz) else rec["duration"],
                speech_ratio=float(active.mean()),
                snr_proxy_db=float(np.percentile(e, 95) - np.percentile(e, 10)),
                voiced_frac=float(voiced.mean()),
                f0_median=float(np.median(f0[voiced])) if voiced.any() else 0.0,
                f0_p05=float(np.percentile(f0[voiced], 5)) if voiced.any() else 0.0,
                f0_p95=float(np.percentile(f0[voiced], 95)) if voiced.any() else 0.0,
            )
            f0s[f"{r['gender']}/{r['id']}"] = f0.astype(np.float16)
        except Exception as exc:  # noqa: BLE001 - recorded in audit
            rec.update(corrupt=True, error=str(exc))
        rec["text_norm"] = norm(r["text"] or "")
        rows.append(rec)
    return rows, f0s


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data_cache")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit-units", type=int, default=0, help="debug: only N row groups")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "f0").mkdir(parents=True, exist_ok=True)
    shards = find_shards()
    units = [(p, rg, str(out)) for p in shards for rg in range(pq.ParquetFile(p).num_row_groups)]
    if args.limit_units:
        units = units[: args.limit_units]
    print(f"{len(shards)} shards, {len(units)} row groups", flush=True)
    all_rows: list[dict] = []
    f0_all: dict[str, np.ndarray] = {}
    t0 = time.time()
    with Pool(args.workers) as pool:
        for i, (rows, f0s) in enumerate(pool.imap_unordered(process_unit, units)):
            all_rows.extend(rows)
            f0_all.update(f0s)
            print(f"[{i + 1}/{len(units)}] {len(all_rows)} utts {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(all_rows).sort_values(["gender", "id"]).reset_index(drop=True)
    df.to_parquet(out / "meta.parquet", index=False)
    keys = sorted(f0_all)
    lens = np.array([len(f0_all[k]) for k in keys], dtype=np.int64)
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]])
    np.save(out / "f0" / "f0_concat.npy", np.concatenate([f0_all[k] for k in keys]))
    pd.DataFrame({"key": keys, "offset": offs, "length": lens}).to_parquet(out / "f0" / "f0_index.parquet", index=False)
    print("done", len(df), "rows", f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
