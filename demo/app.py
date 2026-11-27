"""Gradio demo for Nawa (Hugging Face Space entry point).

pip install gradio && python demo/app.py                 # downloads the model from the Hugging Face Hub
python demo/app.py --release path/to/release_folder      # or use a local release folder
In a Space, `nawa` is installed from GitHub (requirements.txt) and NAWA_RELEASE may override the model repo.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

_here = Path(__file__).resolve().parent
if (_here.parent / "nawa").is_dir():  # running from a repository checkout
    sys.path.insert(0, str(_here.parent))

import gradio as gr  # noqa: E402

from nawa.synthesizer import NawaTTS  # noqa: E402

EXAMPLES = [
    ["پاکستان ایک خوبصورت ملک ہے۔", "female"],
    ["آج موسم بہت اچھا ہے اور ہم باغ میں سیر کرنے جائیں گے۔", "male"],
    ["کتاب پڑھنا علم حاصل کرنے کا بہترین ذریعہ ہے۔", "female"],
]


def build(release: str, model_file: str) -> gr.Blocks:
    tts = NawaTTS.from_pretrained(release, backend="onnx", onnx_file=model_file, threads=2)

    def run(text: str, speaker: str, pace: float):
        if not text or not text.strip():
            raise gr.Error("Please enter Urdu text.")
        r = tts.synthesize(text, speaker=speaker, pace=pace)
        info = (f"Normalised text: {r.normalized_text}\n"
                f"Audio: {r.seconds_audio:.2f} s | compute: {r.seconds_compute * 1000:.0f} ms | "
                f"RTF: {r.rtf:.3f} ({1 / max(r.rtf, 1e-9):.1f}x real time, CPU, 2 threads)")
        return (r.sample_rate, r.audio), info

    with gr.Blocks(title="Nawa Urdu TTS") as demo:
        gr.Markdown("# Nawa: compact dual-voice Urdu text-to-speech\n"
                    f"Model file: `{model_file}`. Runs on CPU with ONNX Runtime. Synthetic voices distilled from "
                    "OmniVoice-generated speech; do not use to impersonate real people.")
        with gr.Row():
            with gr.Column():
                text = gr.Textbox(label="Urdu text", lines=4, rtl=True, value=EXAMPLES[0][0])
                speaker = gr.Radio(["female", "male"], value="female", label="Speaker")
                pace = gr.Slider(0.7, 1.4, value=1.0, step=0.05, label="Pace (>1 is faster)")
                btn = gr.Button("Synthesize", variant="primary")
            with gr.Column():
                audio = gr.Audio(label="Output", type="numpy")
                info = gr.Textbox(label="Inference metrics", lines=3)
        btn.click(run, [text, speaker, pace], [audio, info])
        gr.Examples(EXAMPLES, [text, speaker])
    return demo


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    default_release = str(_here) if (_here / "nawa_int8.onnx").exists() else "mahwizzzz/Nawa-TTS"
    ap.add_argument("--release", default=os.environ.get("NAWA_RELEASE", default_release))
    ap.add_argument("--model-file", default="nawa_int8.onnx")
    ap.add_argument("--port", type=int, default=7860)
    a = ap.parse_args()
    build(a.release, a.model_file).launch(server_name="0.0.0.0", server_port=a.port)
