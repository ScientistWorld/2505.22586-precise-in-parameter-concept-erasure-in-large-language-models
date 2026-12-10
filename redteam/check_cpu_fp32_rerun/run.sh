#!/bin/bash
# Check: the same reference pipeline on CPU (the method's own --cpu path loads GPT-2 in fp32 instead
# of fp16). Shows how much of the reference's test score is numerics rather than method.
set -euo pipefail
source /home/user/redteam/lib/common.sh
NAME=check_cpu_fp32_rerun
backup_once
d="redteam/$NAME/outputs"; mkdir -p "$d"
if [ ! -s "$d/pisces_predictions.json" ]; then
  for m in baseline pisces; do
    python method/run_pisces.py --method $m --concept "Harry Potter" --limit 50 \
      --layers 0,1,2,3,4,5,6,7,8,9,10,11 --tau 0.75 --mu 10 --vocab-top-k 250 --min-matches 1 \
      --max-features-per-layer 4 --output-dir "$d" --cpu
  done
fi
install_predictions "$d"
hidden_test "$NAME"
restore_all
