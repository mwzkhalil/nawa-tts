# Training Nawa

This folder reproduces Nawa from the dataset to the released ONNX files. All commands run from `training/`
with the repository installed (`pip install -e "..[train]"`). Every number in the top-level README is read from
files in this folder.

```
configs/        base.yaml, nawa_{4m,8m,12m}.yaml, experiments/ (ablations E06-E08)
nawa_train/     data streaming, losses, critics, training loops (the model itself is in ../nawa/model)
scripts/        data audit and preparation, run queues, model selection, export, release, listening test
evaluation/     evaluate.py (test/validation), evaluate_ood.py (FLEURS), results*/ summaries per system
benchmarks/     benchmark_cpu.py and results/
experiments/    registry.csv/json and each run's config, metadata (seed, commit, data version) and log
reports/        dataset audit
tests/          unit tests (pytest)
release/        model card for the Hugging Face repository
```

## Data

[mahwizzzz/sig](https://huggingface.co/datasets/mahwizzzz/sig): 33,061 Urdu sentences, each spoken by
OmniVoice in a female and a male voice. That gives 66,122 clips and 115.2 hours of 16-bit mono WAV at 22.05 kHz
(snapshot `11b26b1c`). The audit (`reports/dataset_audit/`) found no corrupt, duplicated or silent audio. The
two voices are internally consistent and clearly separated (ECAPA cosine 0.77 / 0.66 within, 0.23 across).

Clips are removed if their text contains Latin script (639) or digits (314), because OmniVoice's reading of
these can't be checked. Also removed: text that is empty after normalisation (286), clips at the 15 s
generation cap (69), and clips with implausible speaking rates (65). That leaves 64,749 clips. Splits are a
hash of the normalised sentence, so both voices of a sentence and every duplicate fall in the same split:
train 111.1 h, validation 342 + 342 clips, test 346 + 346 clips, with no sentence shared between splits.

The sentence sources are not documented on the dataset card. Much of the text is Urdu translation of Qur'anic
verses.

```bash
python scripts/audit_dataset.py --out data_cache --workers 10    # audio statistics + F0 (Praat), ~5 min
python scripts/prepare_data.py                                   # filters, splits, tokenizers, statistics
python scripts/make_audit_report.py                              # reports/dataset_audit/
```

Audio streams straight from the Hugging Face parquet cache during training. Only F0 (72 MB) is precomputed.

## Models

| Config | Acoustic | Vocoder | Total | d / FFN / layers |
|---|---:|---:|---:|---|
| `nawa_4m.yaml` | 1.90M | 2.10M | 4.00M | 128 / 384 / 3+3 |
| `nawa_8m.yaml` | 5.87M | 2.10M | 7.97M | 192 / 768 / 3+4 |
| `nawa_12m.yaml` | 10.01M | 2.10M | 12.11M | 256 / 1024 / 3+4 |

The aligner (0.24–0.49M) and the critics (3.0M) are used only in training and are not counted.

## Training

```bash
scripts/run_vocoder.sh                     # E04: spectral losses, 40k steps -> E05: + adversarial, 30k steps
scripts/run_queue.sh configs/nawa_4m.yaml:E01_nawa_4m configs/nawa_8m.yaml:E02_nawa_8m configs/nawa_12m.yaml:E03_nawa_12m
scripts/run_queue.sh configs/experiments/E06_no_variance.yaml:E06_no_variance \
                     configs/experiments/E07_no_speaker.yaml:E07_no_speaker \
                     configs/experiments/E08_aspirate_tokens.yaml:E08_aspirate_tokens
scripts/run_vocoder_lowspec.sh             # E05b: lower spectral weight (tested, not adopted)
```

Acoustic models train for 30k steps with AdamW (peak lr 5e-4, 2k warm-up, cosine), dynamic batches of up to
16k mel frames, and bf16. The training used one RTX 4060 (8 GB) and one RTX 4000 Ada, about 2 hours per
acoustic model. A first attempt at lr 1e-3 diverged after about 10k steps; its logs are kept in
`experiments/_diverged/`. Seed 1234 everywhere.

## Evaluation and release

```bash
scripts/run_eval_queue.sh select           # validation CER for E01-E03
python scripts/select_model.py             # pre-registered rule -> evaluation/selection.json (Nawa-4M)
scripts/run_eval_queue.sh main; scripts/run_eval_queue.sh sizes; scripts/run_eval_queue.sh ablation
python scripts/export_release.py --acoustic experiments/E01_nawa_4m/best.pt \
       --vocoder experiments/E05_voc_gan/last.pt --out exports/nawa_release
scripts/run_eval_queue.sh onnx exports/nawa_release
python evaluation/evaluate_ood.py --n 100 --system E01_nawa_4m=torch:experiments/E01_nawa_4m/best.pt,experiments/E05_voc_gan/last.pt
python benchmarks/benchmark_cpu.py --release exports/nawa_release --threads 1 4 --n 40
python scripts/paired_stats.py             # paired bootstrap differences -> evaluation/paired_stats.csv
python scripts/prepare_hf_release.py --release exports/nawa_release --out exports/hf
```

Each system's `summary.json` (with 95% bootstrap CIs) and `per_utt.csv` are in `evaluation/results/` (test),
`evaluation/results_val/` and `evaluation/results_ood/`.

## Ablations (Nawa-8M, test set, paired differences)

| Variant | CER | Speaker sim. (same / other) | UTMOS | F0 error |
|---|---:|---:|---:|---:|
| Nawa-8M | 3.1% | 0.755 / 0.198 | 2.42 | 183 cents |
| without pitch and energy (E06) | 3.2% (n.s.) | 0.750 / 0.197 | 2.04 | 208 cents |
| without speaker embedding (E07) | 3.3% (n.s.) | 0.443 / 0.443 | 2.04 | 496 cents |
| aspirated letters as one token (E08) | 3.2% (n.s.) | 0.757 / 0.196 | 2.41 | 186 cents |
| spectral-only vocoder | 2.9% | 0.741 / 0.180 | 1.90 | 177 cents |

Without the speaker embedding the model speaks one averaged voice for both labels. Explicit pitch and energy
matter for naturalness, not for intelligibility. Adversarial vocoder training trades 0.26 points of CER for
+0.52 UTMOS. Lowering the spectral weight further (E05b) gained 0.08 UTMOS but cost 0.45 points of CER, so it
was not adopted.

## Listening test

```bash
python scripts/make_listening_test.py --n-per-speaker 10      # blinded page: listening_test/index.html
python scripts/analyze_listening_test.py path/to/nawa_mos_scores.csv
```

Clips get random names and a random order, and the key is stored separately. Results from the author's
blinded session are in `evaluation/listening_test/`. Send the page to more listeners and pass each CSV to the
analysis script.
