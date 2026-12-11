"""Nawa inference: Urdu text -> 22.05 kHz waveform, female or male voice.

>>> from nawa import Nawa, SAMPLE_RATE
>>> tts = Nawa()                                   # downloads the 8.6 MB INT8 model the first time
>>> audio = tts("پاکستان ایک خوبصورت ملک ہے۔", speaker="male")

Backends: ``onnx`` (default; numpy + onnxruntime only) and ``torch`` (PyTorch checkpoints).
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from nawa.normalize import UrduNormalizer
from nawa.tokenizer import UrduTokenizer

DEFAULT_REPO = "mahwizzzz/Nawa-TTS"
SPEAKERS = {"female": 0, "male": 1}
SAMPLE_RATE = 22050
MODELS = {"int8": "nawa_int8.onnx", "fp16": "nawa_fp16.onnx", "fp32": "nawa_fp32.onnx"}


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    normalized_text: str
    seconds_audio: float
    seconds_compute: float

    @property
    def rtf(self) -> float:
        """Real-time factor: compute time divided by audio duration."""
        return self.seconds_compute / max(self.seconds_audio, 1e-9)


def _resolve(path_or_repo: str, files: list[str]) -> Path:
    if os.path.isdir(path_or_repo):
        return Path(path_or_repo)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(path_or_repo, allow_patterns=files + ["tokenizer.json", "config.json"]))


class NawaTTS:
    """Low-level synthesiser bound to a release folder."""

    def __init__(self, root: str | Path, backend: str = "onnx", onnx_file: str = MODELS["fp16"],
                 threads: int = 1) -> None:
        self.root = Path(root)
        self.tokenizer = UrduTokenizer.load(self.root / "tokenizer.json")
        self.normalizer = UrduNormalizer()
        self.backend = backend
        if backend == "onnx":
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.intra_op_num_threads = threads
            so.inter_op_num_threads = 1
            self.session = ort.InferenceSession(str(self.root / onnx_file), so, providers=["CPUExecutionProvider"])
        elif backend == "torch":
            import torch

            from nawa.model.acoustic import AcousticConfig, NawaAcoustic
            from nawa.model.vocoder import NawaVocoder, VocoderConfig

            torch.set_num_threads(threads)
            a = torch.load(self.root / "acoustic.pt", map_location="cpu", weights_only=False)
            v = torch.load(self.root / "vocoder.pt", map_location="cpu", weights_only=False)
            self.acoustic = NawaAcoustic(AcousticConfig(**a["config"])).eval()
            self.acoustic.load_state_dict(a["model"], strict=False)
            self.vocoder = NawaVocoder(VocoderConfig(**v["config"])).eval()
            self.vocoder.load_state_dict(v["model"])
        else:
            raise ValueError(f"unknown backend {backend!r}")

    @classmethod
    def from_pretrained(cls, path_or_repo: str = DEFAULT_REPO, backend: str = "onnx",
                        onnx_file: str = MODELS["fp16"], threads: int = 1) -> NawaTTS:
        files = [onnx_file] if backend == "onnx" else ["acoustic.pt", "vocoder.pt"]
        return cls(_resolve(path_or_repo, files), backend=backend, onnx_file=onnx_file, threads=threads)

    def encode(self, text: str) -> tuple[str, np.ndarray]:
        norm = self.normalizer(text)
        if not norm:
            raise ValueError("text contains no Urdu characters after normalisation")
        return norm, np.asarray([self.tokenizer.encode(norm)], dtype=np.int64)

    def synthesize(self, text: str, speaker: str = "female", output_path: str | None = None,
                   pace: float = 1.0) -> SynthesisResult:
        if speaker not in SPEAKERS:
            raise ValueError(f"speaker must be one of {sorted(SPEAKERS)}")
        norm, tokens = self.encode(text)
        spk = np.asarray([SPEAKERS[speaker]], dtype=np.int64)
        t0 = time.perf_counter()
        if self.backend == "onnx":
            audio = self.session.run(None, {"tokens": tokens, "speaker": spk,
                                            "pace": np.asarray([pace], dtype=np.float32)})[0][0]
        else:
            import torch

            with torch.inference_mode():
                mel, _ = self.acoustic.infer(torch.from_numpy(tokens), torch.from_numpy(spk), pace=pace)
                audio = self.vocoder(mel)[0].numpy()
        dt = time.perf_counter() - t0
        audio = np.clip(audio, -1.0, 1.0).astype(np.float32)
        if output_path:
            import soundfile as sf

            sf.write(output_path, audio, SAMPLE_RATE)
        return SynthesisResult(audio, SAMPLE_RATE, norm, len(audio) / SAMPLE_RATE, dt)


class Nawa(NawaTTS):
    """Callable synthesiser: ``Nawa()(text, speaker="female") -> np.ndarray`` at 22.05 kHz.

    ``model`` is ``"fp16"`` (12.4 MB, default), ``"int8"`` (8.6 MB) or ``"fp32"``; ``path`` is a Hugging Face repo id or a
    local release folder; ``backend="torch"`` uses the PyTorch checkpoints instead of ONNX.
    """

    def __init__(self, path: str = DEFAULT_REPO, model: str = "fp16", threads: int = 1,
                 backend: str = "onnx") -> None:
        if model not in MODELS:
            raise ValueError(f"model must be one of {sorted(MODELS)}")
        files = [MODELS[model]] if backend == "onnx" else ["acoustic.pt", "vocoder.pt"]
        try:
            super().__init__(_resolve(path, files), backend=backend, onnx_file=MODELS[model], threads=threads)
        except Exception as e:
            if backend != "onnx" or model == "fp16" or "NOT_IMPLEMENTED" not in str(e):
                raise
            import warnings

            import onnxruntime as ort
            warnings.warn(f"{MODELS[model]} needs a newer onnxruntime (installed: {ort.__version__}); "
                          "falling back to fp16. Upgrade with: pip install -U onnxruntime",
                          RuntimeWarning, stacklevel=2)
            super().__init__(_resolve(path, [MODELS["fp16"]]), backend=backend,
                             onnx_file=MODELS["fp16"], threads=threads)

    def __call__(self, text: str, speaker: str = "female", pace: float = 1.0) -> np.ndarray:
        return self.synthesize(text, speaker=speaker, pace=pace).audio


def load_release_info(root: str | Path) -> dict:
    return json.loads((Path(root) / "config.json").read_text(encoding="utf-8"))
