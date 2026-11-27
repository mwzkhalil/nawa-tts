"""CPU inference benchmark for Nawa releases.

Each configuration (model file x backend x threads) runs in a fresh subprocess so
that model-load latency and peak resident memory are measured in isolation.
Real-time factor = synthesis wall time / duration of the generated audio.
Text normalisation + tokenisation time is reported separately and is NOT included
in the synthesis time.

python benchmarks/benchmark_cpu.py --release exports/nawa_8m --threads 1 4 --n 40
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def child(release: str, backend: str, model_file: str, threads: int, texts: list[str], warmup: int) -> dict:
    os.environ["OMP_NUM_THREADS"] = str(threads)
    sys.path[:0] = [str(ROOT.parent), str(ROOT)]
    from nawa.synthesizer import NawaTTS

    t0 = time.perf_counter()
    tts = NawaTTS(Path(release), backend=backend, onnx_file=model_file, threads=threads)
    init_s = time.perf_counter() - t0
    for t in texts[:warmup]:
        tts.synthesize(t, "female")
    synth_s = audio_s = norm_s = 0.0
    per = []
    for i, t in enumerate(texts):
        spk = "female" if i % 2 == 0 else "male"
        a = time.perf_counter()
        tts.encode(t)
        norm_s += time.perf_counter() - a
        r = tts.synthesize(t, spk)
        synth_s += r.seconds_compute
        audio_s += r.seconds_audio
        per.append(r.rtf)
    return {"backend": backend, "model_file": model_file, "threads": threads, "init_seconds": init_s,
            "n_utterances": len(texts), "audio_seconds": audio_s, "synthesis_seconds": synth_s,
            "rtf": synth_s / audio_s, "x_realtime": audio_s / synth_s, "frontend_seconds": norm_s,
            "rtf_per_utt_median": sorted(per)[len(per) // 2],
            "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def cpu_info() -> dict:
    info = {"platform": platform.platform(), "python": platform.python_version(), "logical_cpus": os.cpu_count()}
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        info["cpu"] = platform.processor()
    import onnxruntime
    import torch

    info.update(onnxruntime=onnxruntime.__version__, torch=torch.__version__)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--out", default=None)
    ap.add_argument("--child", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        spec = json.loads(args.child)
        print(json.dumps(child(**spec)))
        return
    sys.path[:0] = [str(ROOT.parent), str(ROOT)]
    import pandas as pd

    m = pd.read_parquet(ROOT / "data_cache" / "manifest.parquet")
    texts = (m[(m["split"] == "test") & (m["exclude_reason"] == "") & (m["gender"] == "female")]
             .sort_values("id")["text"].head(args.n).tolist())
    rel = Path(args.release)
    configs = [("torch", "", t) for t in args.threads]
    for f in ("nawa_fp32.onnx", "nawa_fp16.onnx", "nawa_int8.onnx"):
        if (rel / f).exists():
            configs += [("onnx", f, t) for t in args.threads]
    rows = []
    for backend, f, t in configs:
        spec = {"release": str(rel), "backend": backend, "model_file": f, "threads": t, "texts": texts,
                "warmup": args.warmup}
        env = dict(os.environ, OMP_NUM_THREADS=str(t), CUDA_VISIBLE_DEVICES="")
        out = subprocess.run([sys.executable, __file__, "--release", str(rel), "--child", json.dumps(spec)],
                             capture_output=True, text=True, env=env, check=True)
        row = json.loads(out.stdout.strip().splitlines()[-1])
        row["file_mb"] = ((rel / f).stat().st_size / 1e6 if f else
                          ((rel / "acoustic.pt").stat().st_size + (rel / "vocoder.pt").stat().st_size) / 1e6)
        print(json.dumps(row), flush=True)
        rows.append(row)
    result = {"hardware": cpu_info(), "release": str(rel), "note": "synthesis time excludes text normalisation",
              "results": rows}
    out = Path(args.out or ROOT / "benchmarks" / "results" / f"{rel.name}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
