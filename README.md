# Nawa

Nawa is a small Urdu text-to-speech model with two voices, `female` and `male`. It has 4.0M parameters and
is distilled from [OmniVoice](https://arxiv.org/abs/2604.00688), a large multilingual text-to-speech model:
Nawa learned only from 115 hours of Urdu speech that OmniVoice generated
([mahwizzzz/sig](https://huggingface.co/datasets/mahwizzzz/sig)).

- **Small.** The int8 model is one 8.6 MB ONNX file with both voices.
- **Fast.** On one CPU thread of a desktop processor it runs 125x faster than real time (fp32 graph) and 76x
  (int8 graph), with no GPU.
- **Intelligible.** Whisper makes 3.9% character errors on Nawa and 3.3% on OmniVoice reading the same
  sentences. A larger 8M version (config in `training/`) is level with OmniVoice at 3.1%.

**Model files and audio samples:** [huggingface.co/mahwizzzz/Nawa-TTS](https://huggingface.co/mahwizzzz/Nawa-TTS)
· **Demo:** `python demo/app.py`
· **Paper:** under review

## Quick start

```bash
pip install git+https://github.com/mwzkhalil/nawa-tts
python -m nawa "پاکستان ایک خوبصورت ملک ہے۔" -o hello.wav
python -m nawa "آج موسم بہت اچھا ہے۔" --speaker male -o hello_male.wav
```

From Python:

```python
from nawa import Nawa, SAMPLE_RATE
import soundfile as sf

tts = Nawa()   # downloads the 12.4 MB model from the Hugging Face Hub the first time
sf.write("hello.wav", tts("پاکستان ایک خوبصورت ملک ہے۔"), SAMPLE_RATE)                     # female
sf.write("hello_male.wav", tts("پاکستان ایک خوبصورت ملک ہے۔", speaker="male"), SAMPLE_RATE)
```

`tts(text, speaker, pace)` returns a 22.05 kHz float array; `pace` above 1 speaks faster.
`Nawa(model="fp16")` and `Nawa(model="fp32")` load the larger ONNX files (12.4 MB and 20.3 MB) and
`Nawa(backend="torch")` the PyTorch checkpoints. Text is normalised before synthesis: Arabic code points are
mapped to their Urdu forms, diacritics are removed, and numbers are spoken as Urdu words (`۲۰۲۶` becomes
دو ہزار چھبیس). Latin script is skipped.

For a local web demo, `pip install gradio` and run `python demo/app.py`.

## How it works

Nawa has two parts, trained separately on OmniVoice's audio:

- An **acoustic model** turns Urdu letters into an 80-band mel spectrogram. It is a small non-autoregressive
  transformer in the style of FastPitch that predicts the duration, pitch and energy of each letter. A shared
  model speaks both voices, chosen by a learned speaker embedding. OmniVoice does not expose durations, so
  they are learned during training by a monotonic aligner (Badlani et al., 2022) that is dropped afterwards.
  There is no grapheme-to-phoneme step: the model reads Urdu graphemes directly.
- A **vocoder** turns the spectrogram into audio. It is a ConvNeXt network that runs at the mel frame rate and
  ends in an inverse STFT (as in Vocos), which is why it is fast on a CPU. It was trained first with spectral
  losses and then adversarially.

The training recipe (separate halves, spectral then adversarial vocoder training) follows
[Paradee](https://github.com/sahilmahendrakar/paradee). Nawa differs in that its teacher gives only audio, so
every target is derived from OmniVoice's waveforms, and in speaking two voices from one model.

## Results

Held-out test set: 200 sentences × 2 voices, never seen in training. CER/WER come from Whisper-medium after
the same Urdu normalisation of reference and transcript, so the teacher's score is the floor. Speaker
similarity is the ECAPA cosine to OmniVoice's rendition of the same sentence, in the same voice / the other
voice. Brackets are 95% bootstrap intervals.

| Model | Params | CER | WER | Speaker sim. (same / other) | UTMOS |
|---|---:|---:|---:|---:|---:|
| OmniVoice (teacher) | — | 3.3% [2.9, 3.8] | 12.0% | 1.00 / 0.25 | 3.72 |
| **Nawa-4M** (released default) | 4.00M | 3.9% [3.6, 4.3] | 13.9% | 0.71 / 0.18 | 2.26 |
| Nawa-8M | 7.97M | 3.1% [2.8, 3.5] | 12.0% | 0.76 / 0.20 | 2.42 |
| Nawa-12M | 12.11M | 3.0% [2.7, 3.5] | 11.8% | 0.77 / 0.20 | 2.44 |

Nawa-4M was chosen by a rule fixed before testing: the smallest model within one point of the best
validation CER. UTMOS was trained on English and Japanese ratings, so it is only a relative signal here.

**Formats** (Nawa-4M, AMD Ryzen 5 8500G, ONNX Runtime 1.28, text normalisation excluded):

| File | Size | 1 thread | 4 threads | CER |
|---|---:|---:|---:|---:|
| `nawa_fp32.onnx` | 20.3 MB | 125x real time | 226x | 3.9% |
| `nawa_fp16.onnx` (fp16 weights, fp32 compute) | 12.4 MB | 125x | 249x | 3.9% |
| `nawa_int8.onnx` (dynamic int8) | 8.6 MB | 76x | 108x | 4.0% |

int8 costs no measurable intelligibility (+0.07 points CER, not significant) but is slower than fp32 on this
CPU, because dynamic quantisation adds work per layer that a model this small does not win back.

**Listening.** In a blinded test with one listener (the author), 8 sentences per system, naturalness on a 1–5
scale was 4.00 for OmniVoice, 3.25 for Nawa-8M, 2.62 for Nawa-4M int8 and 2.38 for Nawa-4M. The female voice
of Nawa-8M (4.25) came close to OmniVoice. The male voice is the weakest part of every Nawa model (1.75–2.25).

**Other text.** On 100 FLEURS Urdu sentences (Wikipedia, unlike the training text), Whisper's CER is 6.0% on
Nawa-4M and 4.4% on Nawa-8M.

Full per-voice results, ablations (no pitch/energy, no speaker embedding, other tokenisation, vocoder
stages) and every summary file are in [training/](training/).

## Limitations

- Nawa learned only from OmniVoice, so it repeats OmniVoice's mispronunciations, and its training text is
  mostly formal and religious. Expect more errors on everyday, technical or code-mixed Urdu.
- Short vowels are not written in Urdu, and Nawa infers them from context without a lexicon, so rare words
  can be mispronounced. English words in Latin script are dropped.
- Naturalness is clearly below OmniVoice, mostly because of the small vocoder, and the male voice is weaker
  than the female voice.
- The listening test had one listener. A panel of independent native listeners is still needed.

## Training

Everything needed to reproduce Nawa is in [training/](training/): the data audit and preparation, configs
for the 4M/8M/12M models and the ablations, the training and evaluation code, the CPU benchmark and the
listening-test tools. See [training/README.md](training/README.md).

## License and responsible use

MIT. The training data is MIT-licensed and OmniVoice is Apache-2.0. The two voices are synthetic: do not use
Nawa to impersonate real people, and say that generated audio is synthetic.

## Citation

```bibtex
@software{khalil2026nawa,
  title  = {Nawa: A Compact Dual-Voice Urdu Text-to-Speech Model Distilled from OmniVoice},
  author = {Khalil, Mahwiz},
  year   = {2026},
  url    = {https://github.com/mwzkhalil/nawa-tts}
}
```
