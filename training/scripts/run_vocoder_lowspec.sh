#!/usr/bin/env bash
# E05b: continue the adversarial vocoder (generator + critics) with a lower spectral weight.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=..:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m nawa_train.train_vocoder --config configs/base.yaml --exp E05b_voc_gan_lowspec --stage gan \
  --init experiments/E05_voc_gan/last.pt train_vocoder.gan.w_mel=5.0 train_vocoder.gan.w_stft=1.0 \
  train_vocoder.gan.steps=20000 >> logs/E05b.log 2>&1
