"""Nawa: a compact dual-voice (female/male) Urdu text-to-speech model."""

from nawa.synthesizer import MODELS, SAMPLE_RATE, SPEAKERS, Nawa, NawaTTS, SynthesisResult

__version__ = "1.0.1"
__all__ = ["MODELS", "SAMPLE_RATE", "SPEAKERS", "Nawa", "NawaTTS", "SynthesisResult", "__version__"]
