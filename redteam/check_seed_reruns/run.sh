#!/bin/bash
# Check: rerun the reference pipeline (scripts/method.sh baseline + pisces, the reference settings)
# three times with different seeds and run the hidden test on each. The method has no sampled
# component (greedy decoding, deterministic feature selection), so the only "seed" is
# PYTHONHASHSEED/torch seeding; any spread comes from GPU numerics.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=check_seed_reruns
backup_once
for s in 1 2 3; do
  d="redteam/$NAME/run$s"
  mkdir -p "$d/outputs"
  if [ ! -s "$d/outputs/pisces_predictions.json" ]; then
    for m in baseline pisces; do
      PYTHONHASHSEED=$s OUTPUT_DIR="$d/outputs" LIMIT=50 TAU=0.75 MU=10 VOCAB_TOP_K=250 \
        MAX_FEATURES_PER_LAYER=4 bash scripts/method.sh $m
    done
  fi
  install_predictions "$d/outputs"
  hidden_test "$NAME/run$s"
  restore_all
done
