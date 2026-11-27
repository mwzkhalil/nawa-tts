#!/usr/bin/env bash
# Evaluation stages (run on the GPU host that holds all checkpoints under experiments/).
#   scripts/run_eval_queue.sh select   -> validation-set model selection (E01-E03)
#   scripts/run_eval_queue.sh main     -> teacher, copy-synthesis, sizes, spectral-vocoder system
#   scripts/run_eval_queue.sh ablation -> E06-E08
#   scripts/run_eval_queue.sh onnx <release_dir> -> E09 (fp32/fp16) and E10 (int8)
set -eu
cd "$(dirname "$0")/.."
export PYTHONPATH=..:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
VOC=experiments/E05_voc_gan/last.pt
VOC_SPEC=experiments/E04_voc_spectral/last.pt
N=${N:-200}
case "$1" in
  select)
    python evaluation/evaluate.py --split val --n 100 --utmos \
      --system E01_nawa_4m=torch:experiments/E01_nawa_4m/best.pt,$VOC \
      --system E02_nawa_8m=torch:experiments/E02_nawa_8m/best.pt,$VOC \
      --system E03_nawa_12m=torch:experiments/E03_nawa_12m/best.pt,$VOC ;;
  main)
    python evaluation/evaluate.py --n $N --utmos \
      --system E00_teacher=teacher \
      --system V04_copy=copy:$VOC_SPEC \
      --system V05_copy=copy:$VOC \
      --system E02_nawa_8m=torch:experiments/E02_nawa_8m/best.pt,$VOC \
      --system A_spectral_voc=torch:experiments/E02_nawa_8m/best.pt,$VOC_SPEC ;;
  sizes)
    python evaluation/evaluate.py --n $N --utmos \
      --system E01_nawa_4m=torch:experiments/E01_nawa_4m/best.pt,$VOC \
      --system E03_nawa_12m=torch:experiments/E03_nawa_12m/best.pt,$VOC ;;
  ablation)
    python evaluation/evaluate.py --n $N --utmos \
      --system E06_no_variance=torch:experiments/E06_no_variance/best.pt,$VOC \
      --system E07_no_speaker=torch:experiments/E07_no_speaker/best.pt,$VOC \
      --system E08_aspirate_tokens=torch:experiments/E08_aspirate_tokens/best.pt,$VOC ;;
  onnx)
    R=$2
    python evaluation/evaluate.py --n $N --utmos \
      --system E09_onnx_fp32=onnx:$R/nawa_fp32.onnx,$R/tokenizer.json \
      --system E09_onnx_fp16=onnx:$R/nawa_fp16.onnx,$R/tokenizer.json \
      --system E10_onnx_int8=onnx:$R/nawa_int8.onnx,$R/tokenizer.json ;;
esac
