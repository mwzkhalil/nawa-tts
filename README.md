# Nawa · نوا

**Urdu text-to-speech, distilled to 4 million parameters.**

[Model & audio samples](https://huggingface.co/mahwizzzz/Nawa-TTS) · [Dataset](https://huggingface.co/datasets/mahwizzzz/sig) · [Training](training/) · [MIT license](LICENSE)

Nawa is a compact, offline Urdu TTS model with male and female voices. Distilled from [OmniVoice](https://arxiv.org/abs/2604.00688) using approximately 115 hours of synthetic Urdu speech, it runs entirely on a CPU.

| Parameters | Smallest export | Peak CPU speed | CER |
| :---: | :---: | :---: | :---: |
| **4.0M** | **8.6 MB** | **249×** real time | **3.9%** |

<sub>Size: INT8. Peak speed: FP16 weights, FP32 compute, four threads. CER: FP32/FP16. These are different export configurations.</sub>

## Benchmarks

![Nawa benchmark charts: character error rate across model sizes and CPU speed across ONNX formats](assets/nawa-benchmarks.svg)

| Model | Params | CER ↓ | WER ↓ | Speaker similarity ↑ | UTMOS ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| OmniVoice | — | 3.3% | 12.0% | 1.00 | 3.72 |
| **Nawa-4M** | **4.00M** | 3.9% | 13.9% | 0.71 | 2.26 |
| Nawa-8M | 7.97M | 3.1% | 12.0% | 0.76 | 2.42 |
| Nawa-12M | 12.11M | 3.0% | 11.8% | 0.77 | 2.44 |

<sub>Held-out evaluation: 200 unseen sentences × two voices; Whisper-medium CER/WER after Urdu normalisation; same-voice ECAPA cosine similarity. CPU: AMD Ryzen 5 8500G, ONNX Runtime 1.28, excluding text normalisation. UTMOS is not validated here for Urdu.</sub>

<details>
<summary>ONNX exports, out-of-domain evaluation & listening results</summary>

| Export | Size | 1 thread | 4 threads | CER |
| --- | ---: | ---: | ---: | ---: |
| FP32 | 20.3 MB | 125× | 226× | 3.9% |
| FP16 | 12.4 MB | 125× | 249× | 3.9% |
| INT8 | 8.6 MB | 76× | 108× | 4.0% |

95% bootstrap CER intervals: OmniVoice 2.9–3.8%, Nawa-4M 3.6–4.3%, Nawa-8M 2.8–3.5%, Nawa-12M 2.7–3.5%. The 4M release was selected by a predefined validation-CER rule. Dynamic INT8 reduces file size but is slower on the tested CPU.

On 100 FLEURS Urdu sentences, CER is 6.0% for Nawa-4M and 4.4% for Nawa-8M. A blinded, single-author listening test (eight sentences per system, 1–5 scale) gave OmniVoice 4.00, Nawa-8M 3.25, Nawa-4M INT8 2.62 and Nawa-4M 2.38. These are preliminary, not population-level MOS estimates.

</details>

## Quick start

```bash
pip install git+https://github.com/mwzkhalil/nawa-tts
python -m nawa "پاکستان ایک خوبصورت ملک ہے۔" -o hello.wav
python -m nawa "آج موسم بہت اچھا ہے۔" --speaker male -o male.wav
```

```python
from nawa import Nawa, SAMPLE_RATE
import soundfile as sf

tts = Nawa()
sf.write("hello.wav", tts("پاکستان ایک خوبصورت ملک ہے۔"), SAMPLE_RATE)
```

The default download is 12.4 MB. Select `model="fp16"` or `model="fp32"`, or use `backend="torch"`. Synthesis returns 22.05 kHz audio; set `speaker="male"` or adjust `pace` for speaking speed.

Local demo: `pip install gradio` · `python demo/app.py`

## Architecture

```mermaid
flowchart LR
    A[Urdu text] --> B[Normalisation]
    B --> C[FastPitch-style acoustic model]
    S[Speaker embedding] --> C
    C --> D[80-bin mel]
    D --> E[ConvNeXt + iSTFT vocoder]
    E --> F[22.05 kHz audio]
```

**Research contribution.** Nawa explores waveform-only distillation for low-resource Urdu synthesis: the student receives no teacher alignments or internal features. A training-only monotonic aligner learns durations directly from synthetic waveforms; a shared grapheme-based acoustic model and a Vocos-style vocoder support both voices without a separate pronunciation lexicon or GPU at inference.

The training recipe builds on [Paradee](https://github.com/sahilmahendrakar/paradee), FastPitch and Vocos. Configurations, ablations, evaluation scripts and CPU benchmarks are available in [training/](training/).

## Limitations

Naturalness remains below OmniVoice, particularly for the male voice. Formal and religious text dominates training; rare words, unwritten short vowels and code-mixed Urdu are challenging. Latin-script words are skipped. Independent native-speaker listening tests are still needed.

## Citation

Paper under review. Code and training data are MIT-licensed; OmniVoice is Apache-2.0. Both voices are synthetic; disclose generated audio and do not impersonate real people.

```bibtex
@software{khalil2026nawa,
  title  = {Nawa: A Compact Dual-Voice Urdu Text-to-Speech Model Distilled from OmniVoice},
  author = {Khalil, Mahwiz},
  year   = {2026},
  url    = {https://github.com/mwzkhalil/nawa-tts}
}
```
