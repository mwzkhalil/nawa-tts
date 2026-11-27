"""Out-of-domain intelligibility on FLEURS Urdu (Wikipedia-domain sentences).

For up to N unique test sentences without Latin script, Nawa synthesises each sentence with both voices and
Whisper-medium transcribes (a) the Nawa audio and (b) the real FLEURS human recording of the same sentence.
The human-recording error rate measures how hard the domain is for the recogniser itself.

python evaluation/evaluate_ood.py --n 100 --system E02=torch:<acoustic.pt>,<vocoder.pt> [--system ...]
"""

from __future__ import annotations

import argparse
import glob
import io
import json
import os
import sys
from pathlib import Path

import jiwer
import librosa
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent), str(ROOT)]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "evaluation"))
from evaluate import SR, Scorers, asr_text, bootstrap_ci  # noqa: E402

OUT = ROOT / "evaluation" / "results_ood"


def fleurs_test(n: int) -> pd.DataFrame:
    root = os.path.expanduser("~/.cache/huggingface/hub/datasets--google--fleurs/snapshots")
    f = glob.glob(os.path.join(root, "*", "parquet-data", "ur_pk", "test-*.parquet"))
    if not f:
        from huggingface_hub import hf_hub_download

        f = [hf_hub_download("google/fleurs", "parquet-data/ur_pk/test-00000-of-00001.parquet", repo_type="dataset")]
    t = pq.read_table(f[0], columns=["id", "raw_transcription", "audio"]).to_pandas()
    t = t[~t["raw_transcription"].str.contains(r"[A-Za-z]", regex=True)]
    t = t.drop_duplicates("id").sort_values("id").head(n).reset_index(drop=True)
    return t


def summarise(per: pd.DataFrame) -> dict:
    out = {}
    for grp, g in [("all", per)] + list(per.groupby("speaker")):
        d = {"n": len(g)}
        for m in ("wer", "cer", "utmos"):
            v = g[m].to_numpy(dtype=float)
            lo, hi = bootstrap_ci(v)
            d[m] = {"mean": float(np.nanmean(v)), "ci95": [lo, hi]}
        d["corpus_cer"] = float(jiwer.cer(list(g["ref_text"]), list(g["hyp_text"])))
        out[grp] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--system", action="append", default=[])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    df = fleurs_test(args.n)
    sc = Scorers(True, args.device)
    refs = [asr_text(t) for t in df["raw_transcription"]]

    # human recordings
    human = []
    for a in df["audio"]:
        w, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
        human.append(librosa.resample(w, orig_sr=sr, target_sr=SR) if sr != SR else w)
    systems = [("human_fleurs", None)] + [tuple(s.split("=", 1)) for s in args.system]
    from export_release import load_acoustic, load_vocoder

    from nawa.normalize import UrduNormalizer

    norm = UrduNormalizer()
    for name, spec in systems:
        rows_w, meta = [], []
        if spec is None:
            for i, w in enumerate(human):
                rows_w.append(w)
                meta.append((df["id"][i], "human"))
        else:
            a_path, v_path = spec.split(":", 1)[1].split(",")
            ac, _, tok = load_acoustic(a_path)
            voc, _ = load_vocoder(v_path)
            ac, voc = ac.to(args.device), voc.to(args.device)
            with torch.inference_mode():
                for spk_name, spk in (("female", 0), ("male", 1)):
                    for i, t in enumerate(df["raw_transcription"]):
                        toks = torch.tensor([tok.encode(norm(t))], device=args.device)
                        mel, _ = ac.infer(toks, torch.tensor([spk], device=args.device))
                        rows_w.append(np.clip(voc(mel)[0].float().cpu().numpy(), -1, 1))
                        meta.append((df["id"][i], spk_name))
        hyps = sc.transcribe(rows_w)
        rows = []
        idx = {v: k for k, v in enumerate(df["id"])}
        (OUT / name / "audio").mkdir(parents=True, exist_ok=True)
        for (uid, spk), w, h in zip(meta, rows_w, hyps, strict=True):
            r = refs[idx[uid]]
            hh = asr_text(h)
            rows.append({"id": uid, "speaker": spk, "ref_text": r, "hyp_text": hh, "wer": jiwer.wer(r, hh),
                         "cer": jiwer.cer(r, hh), "utmos": sc.mos(w), "seconds": len(w) / SR})
            if len(rows) <= 6:
                sf.write(OUT / name / "audio" / f"{spk}_{uid}.wav", w, SR)
        per = pd.DataFrame(rows)
        per.to_csv(OUT / name / "per_utt.csv", index=False)
        s = {"system": name, "spec": spec, "dataset": "google/fleurs ur_pk test", "n_sentences": len(df),
             **summarise(per)}
        (OUT / name / "summary.json").write_text(json.dumps(s, indent=1, ensure_ascii=False))
        print(name, json.dumps({k: round(v["mean"], 4) for k, v in s["all"].items() if isinstance(v, dict)}),
              flush=True)


if __name__ == "__main__":
    main()
