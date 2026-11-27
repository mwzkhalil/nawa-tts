#!/usr/bin/env bash
# Vocoder: spectral-only stage (E04) then adversarial stage initialised from it (E05).
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=..:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python -m nawa_train.train_vocoder --config configs/base.yaml --exp E04_voc_spectral --stage spectral >> logs/E04.log 2>&1
python -m nawa_train.train_vocoder --config configs/base.yaml --exp E05_voc_gan --stage gan \
  --init experiments/E04_voc_spectral/last.pt >> logs/E05.log 2>&1
