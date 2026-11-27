"""Command line: python -m nawa "اردو متن" --speaker male -o out.wav"""

from __future__ import annotations

import argparse

from nawa.synthesizer import DEFAULT_REPO, MODELS, Nawa


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m nawa", description="Urdu text-to-speech (female/male).")
    ap.add_argument("text", help="Urdu text to speak")
    ap.add_argument("-o", "--output", default="nawa.wav", help="output WAV path (22.05 kHz)")
    ap.add_argument("--speaker", choices=["female", "male"], default="female")
    ap.add_argument("--model", choices=sorted(MODELS), default="int8", help="ONNX precision")
    ap.add_argument("--pace", type=float, default=1.0, help="speaking rate; >1 is faster")
    ap.add_argument("--path", default=DEFAULT_REPO, help="Hugging Face repo id or local release folder")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    r = Nawa(a.path, model=a.model, threads=a.threads).synthesize(a.text, speaker=a.speaker, output_path=a.output,
                                                                  pace=a.pace)
    print(f"{a.output}: {r.seconds_audio:.2f} s of audio in {r.seconds_compute * 1000:.0f} ms "
          f"({1 / max(r.rtf, 1e-9):.0f}x real time)")


if __name__ == "__main__":
    main()
