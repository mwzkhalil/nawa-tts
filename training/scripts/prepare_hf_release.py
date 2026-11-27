"""Assemble the Hugging Face model repository and the Gradio Space folder (no upload is performed).

python scripts/prepare_hf_release.py --release exports/nawa_release --out exports/hf
-> exports/hf/model (weights, tokenizer, config, model card, samples) and exports/hf/space (Gradio app)
Upload with scripts/upload_hf.py.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]          # training/
REPO = ROOT.parent

SPACE_README = """---
title: Nawa Urdu TTS
emoji: 🗣️
colorFrom: green
colorTo: blue
sdk: gradio
app_file: app.py
pinned: false
license: mit
models:
- mahwizzzz/Nawa-TTS
---

# Nawa: compact dual-voice Urdu text-to-speech

Demo of [mahwizzzz/Nawa-TTS](https://huggingface.co/mahwizzzz/Nawa-TTS), a 4.0M-parameter Urdu TTS model with a
female and a male voice. It runs on the CPU with ONNX Runtime (INT8, 8.6 MB). The voices are synthetic; do not
use them to impersonate real people. Code: https://github.com/mwzkhalil/nawa-tts
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--release", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", default=str(ROOT / "evaluation" / "samples"))
    a = ap.parse_args()
    rel, out = Path(a.release), Path(a.out)
    model, space = out / "model", out / "space"
    for d in (model, space):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    for f in ("nawa_int8.onnx", "nawa_fp16.onnx", "nawa_fp32.onnx", "acoustic.pt", "vocoder.pt", "tokenizer.json",
              "config.json"):
        shutil.copy2(rel / f, model / f)
    shutil.copy2(ROOT / "release" / "MODEL_CARD.md", model / "README.md")
    if Path(a.samples).exists():
        shutil.copytree(a.samples, model / "samples")
    shutil.copy2(REPO / "demo" / "app.py", space / "app.py")
    (space / "requirements.txt").write_text("git+https://github.com/mwzkhalil/nawa-tts\ngradio\n")
    (space / "README.md").write_text(SPACE_README, encoding="utf-8")
    print("model:", sorted(p.name for p in model.iterdir()))
    print("space:", sorted(p.name for p in space.iterdir()))


if __name__ == "__main__":
    main()
