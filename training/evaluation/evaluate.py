"""Matched-utterance evaluation of Nawa systems against OmniVoice teacher references.

Systems (``--system`` may be repeated, ``name=spec``):
  teacher                         teacher recordings themselves (E00)
  copy:<vocoder.pt>               teacher log-mel -> Nawa vocoder (reference-conditioned)
  torch:<acoustic.pt>,<voc.pt>    free-running PyTorch synthesis
  onnx:<model.onnx>,<tok.json>    free-running ONNX Runtime synthesis (CPU)

Metrics per utterance: Whisper WER/CER, ECAPA speaker cosine to the teacher's
rendition by the same speaker and by the other speaker, DTW log-mel L1, F0 RMSE
(cents) and V/UV agreement on the DTW path, duration ratio, optional UTMOS.

python evaluation/evaluate.py --n 200 --system E00=teacher --system E02=torch:...
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import jiwer
import librosa
import numpy as np
import pandas as pd
import parselmouth
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT.parent), str(ROOT)]
sys.path.insert(0, str(ROOT / "scripts"))
from nawa_train.common import load_manifest, shard_dir  # noqa: E402
from nawa_train.stream import load_fixed  # noqa: E402

from nawa.model.audio import LogMel  # noqa: E402
from nawa.normalize import UrduNormalizer  # noqa: E402
from nawa.tokenizer import UrduTokenizer  # noqa: E402

SR = 22050
NORM = UrduNormalizer()
OUT = ROOT / "evaluation" / "results"


def asr_text(s: str) -> str:
    """Normalisation applied to both reference and hypothesis before WER/CER."""
    s = NORM(s)
    for p in "۔،؟!":
        s = s.replace(p, " ")
    return " ".join(s.split())


def test_set(n: int, split: str = "test") -> pd.DataFrame:
    m = load_manifest(str(ROOT / "data_cache"))
    t = m[m["split"] == split]
    both = t.groupby("id")["gender"].nunique()
    ids = sorted(both[both == 2].index)[:n]
    return t[t["id"].isin(ids)].sort_values(["gender", "id"]).reset_index(drop=True)


# ----------------------------------------------------------------------------- synthesis
def synthesize(spec: str, df: pd.DataFrame, refs: dict[str, np.ndarray], out_dir: Path,
               device: str = "cuda") -> dict[str, np.ndarray]:
    out_dir.mkdir(parents=True, exist_ok=True)
    kind, _, arg = spec.partition(":")
    wavs: dict[str, np.ndarray] = {}
    if kind == "teacher":
        return refs
    if kind == "copy":
        from export_release import load_vocoder

        voc, _ = load_vocoder(arg)
        voc = voc.to(device)
        mel_fn = LogMel().to(device)
        with torch.inference_mode():
            for k, w in refs.items():
                wavs[k] = voc(mel_fn(torch.from_numpy(w).to(device)[None]))[0].cpu().numpy()
    elif kind == "torch":
        from export_release import load_acoustic, load_vocoder

        a_path, v_path = arg.split(",")
        ac, _, tok = load_acoustic(a_path)
        voc, _ = load_vocoder(v_path)
        ac, voc = ac.to(device), voc.to(device)
        with torch.inference_mode():
            for r in df.itertuples():
                t = torch.tensor([tok.encode(r.text_norm)], device=device)
                spk = torch.tensor([0 if r.gender == "female" else 1], device=device)
                mel, _ = ac.infer(t, spk)
                wavs[r.key] = voc(mel)[0].float().cpu().numpy()
    elif kind == "onnx":
        import onnxruntime as ort

        model, tok_path = arg.split(",")
        tok = UrduTokenizer.load(tok_path)
        so = ort.SessionOptions()
        so.intra_op_num_threads = 4
        sess = ort.InferenceSession(model, so, providers=["CPUExecutionProvider"])
        for r in df.itertuples():
            wavs[r.key] = sess.run(None, {"tokens": np.array([tok.encode(r.text_norm)], dtype=np.int64),
                                          "speaker": np.array([0 if r.gender == "female" else 1], dtype=np.int64),
                                          "pace": np.array([1.0], dtype=np.float32)})[0][0]
    else:
        raise ValueError(spec)
    for k, w in wavs.items():
        w = np.clip(w, -1, 1).astype(np.float32)
        wavs[k] = w
        sf.write(out_dir / f"{k.replace('/', '_')}.wav", w, SR)
    return wavs


# ----------------------------------------------------------------------------- metrics
class Scorers:
    def __init__(self, use_utmos: bool, device: str = "cuda") -> None:
        self.device = device
        dtype = torch.float16 if device == "cuda" else torch.float32
        from transformers import WhisperForConditionalGeneration, WhisperProcessor

        self.asr_proc = WhisperProcessor.from_pretrained("openai/whisper-medium")
        self.asr = WhisperForConditionalGeneration.from_pretrained("openai/whisper-medium",
                                                                   torch_dtype=dtype).to(device).eval()
        from speechbrain.inference.speaker import EncoderClassifier

        self.spk = EncoderClassifier.from_hparams("speechbrain/spkrec-ecapa-voxceleb", run_opts={"device": device},
                                                  savedir=str(ROOT / "checkpoints" / "ecapa"))
        self.utmos = None
        if use_utmos:
            try:
                self.utmos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(device)
            except Exception as exc:  # noqa: BLE001
                print("UTMOS unavailable:", exc)
        self.mel = LogMel()

    @torch.inference_mode()
    def transcribe(self, wavs: list[np.ndarray], batch: int = 4) -> list[str]:
        """Greedy Whisper-medium decoding, language forced to Urdu, <= 30 s per clip."""
        out: list[str] = []
        for i in range(0, len(wavs), batch):
            chunk = [librosa.resample(w, orig_sr=SR, target_sr=16000) for w in wavs[i : i + batch]]
            feats = self.asr_proc(chunk, sampling_rate=16000, return_tensors="pt").input_features
            ids = self.asr.generate(feats.to(self.device, self.asr.dtype), language="urdu", task="transcribe", max_new_tokens=200,
                                    num_beams=1, do_sample=False)
            out.extend(self.asr_proc.batch_decode(ids, skip_special_tokens=True))
        return out

    @torch.inference_mode()
    def embed(self, w: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(librosa.resample(w, orig_sr=SR, target_sr=16000)).to(self.device)[None]
        e = self.spk.encode_batch(x)[0, 0]
        return (e / e.norm()).cpu().numpy()

    @torch.inference_mode()
    def mos(self, w: np.ndarray) -> float:
        if self.utmos is None:
            return float("nan")
        x = torch.from_numpy(librosa.resample(w, orig_sr=SR, target_sr=16000)).to(self.device)[None]
        return float(self.utmos(x, 16000))


def f0_track(w: np.ndarray, gender: str) -> np.ndarray:
    lo, hi = (100.0, 600.0) if gender == "female" else (60.0, 400.0)
    p = parselmouth.Sound(w.astype(np.float64), SR).to_pitch_ac(time_step=256 / SR, pitch_floor=lo, pitch_ceiling=hi)
    return p.selected_array["frequency"]


def acoustic_metrics(sc: Scorers, w: np.ndarray, ref: np.ndarray, gender: str) -> dict[str, float]:
    def norm_mel(x: np.ndarray) -> np.ndarray:
        x = x / (np.sqrt(np.mean(x**2)) + 1e-8) * 0.1
        return sc.mel(torch.from_numpy(x)).numpy()

    a, b = norm_mel(w), norm_mel(ref)
    _, path = librosa.sequence.dtw(X=a, Y=b, metric="euclidean")
    path = path[::-1]
    dtw_l1 = float(np.mean(np.abs(a[:, path[:, 0]] - b[:, path[:, 1]])))
    fa, fb = f0_track(w, gender), f0_track(ref, gender)
    ia = np.clip(path[:, 0], 0, len(fa) - 1)
    ib = np.clip(path[:, 1], 0, len(fb) - 1)
    va, vb = fa[ia] > 0, fb[ib] > 0
    both = va & vb
    cents = 1200 * np.log2(fa[ia][both] / fb[ib][both]) if both.any() else np.array([np.nan])
    return {"dtw_logmel_l1": dtw_l1, "f0_rmse_cents": float(np.sqrt(np.mean(cents**2))),
            "vuv_agreement": float(np.mean(va == vb)), "duration_ratio": len(w) / len(ref)}


def bootstrap_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def summarise(per: pd.DataFrame) -> dict:
    metrics = ["wer", "cer", "spk_sim_same", "spk_sim_cross", "dtw_logmel_l1", "f0_rmse_cents", "vuv_agreement",
               "duration_ratio", "utmos"]
    out = {}
    for grp, g in [("all", per)] + list(per.groupby("gender")):
        d = {"n": len(g)}
        for m in metrics:
            if m not in g:
                continue
            v = g[m].to_numpy(dtype=float)
            lo, hi = bootstrap_ci(v)
            d[m] = {"mean": float(np.nanmean(v)), "ci95": [lo, hi]}
        # corpus-level error rates (errors summed over utterances)
        d["corpus_wer"] = float(jiwer.wer(list(g["ref_text"]), list(g["hyp_text"])))
        d["corpus_cer"] = float(jiwer.cer(list(g["ref_text"]), list(g["hyp_text"])))
        out[grp] = d
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200, help="number of test sentences (x2 speakers)")
    ap.add_argument("--system", action="append", required=True, help="name=spec")
    ap.add_argument("--utmos", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--split", default="test", choices=["val", "test"],
                    help="val is used for model selection; test only for final reporting")
    ap.add_argument("--out", default=None, help="results directory (default evaluation/results[_val])")
    args = ap.parse_args()
    global OUT
    OUT = Path(args.out) if args.out else ROOT / "evaluation" / ("results" if args.split == "test" else "results_val")
    df = test_set(args.n, args.split)
    refs_list = load_fixed(df, shard_dir(), str(ROOT / "data_cache"),
                           UrduTokenizer.load(ROOT / "assets" / "tokenizer_grapheme.json"))
    refs = {u.key: u.wav for u in refs_list}
    sc = Scorers(args.utmos, args.device)
    ref_emb = {k: sc.embed(w) for k, w in refs.items()}
    for item in args.system:
        name, spec = item.split("=", 1)
        print(f"== {name}: {spec}", flush=True)
        wavs = synthesize(spec, df, refs, OUT / name / "audio", args.device)
        keys = list(df["key"])
        hyps = sc.transcribe([wavs[k] for k in keys])
        rows = []
        for r, hyp in zip(df.itertuples(), hyps, strict=True):
            w = wavs[r.key]
            other = ("male/" if r.gender == "female" else "female/") + r.id
            ref_t, hyp_t = asr_text(r.text_norm), asr_text(hyp)
            e = sc.embed(w)
            row = {"key": r.key, "id": r.id, "gender": r.gender, "ref_text": ref_t, "hyp_text": hyp_t,
                   "wer": jiwer.wer(ref_t, hyp_t), "cer": jiwer.cer(ref_t, hyp_t),
                   "spk_sim_same": float(e @ ref_emb[r.key]), "spk_sim_cross": float(e @ ref_emb[other]),
                   "utmos": sc.mos(w), "seconds": len(w) / SR}
            if spec != "teacher":
                row.update(acoustic_metrics(sc, w, refs[r.key], r.gender))
            rows.append(row)
        per = pd.DataFrame(rows)
        (OUT / name).mkdir(parents=True, exist_ok=True)
        per.to_csv(OUT / name / "per_utt.csv", index=False)
        summ = {"system": name, "spec": spec, "split": args.split, "n_sentences": args.n, "asr": "openai/whisper-medium",
                "speaker_encoder": "speechbrain/spkrec-ecapa-voxceleb", **summarise(per)}
        (OUT / name / "summary.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
        print(json.dumps({k: summ["all"][k] for k in ("corpus_wer", "corpus_cer")}), flush=True)


if __name__ == "__main__":
    main()
