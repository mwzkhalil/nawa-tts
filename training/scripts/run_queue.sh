#!/usr/bin/env bash
# Run acoustic experiments sequentially: scripts/run_queue.sh cfg1:exp1 cfg2:exp2 ...
# Each run resumes from experiments/<exp>/last.pt if present.
set -u
cd "$(dirname "$0")/.."
export PYTHONPATH=..:. PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
STEPS=${STEPS:-30000}
mkdir -p logs
for item in "$@"; do
  cfg=${item%%:*}; exp=${item##*:}
  python -m nawa_train.train_acoustic --config "$cfg" --exp "$exp" train_acoustic.steps=$STEPS >> "logs/$exp.log" 2>&1
done
