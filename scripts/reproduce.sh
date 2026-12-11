#!/bin/bash
# End-to-end reproduction of the stored reference scores (1 GPU, ~2 h):
# reference method + baselines -> outputs/, then train and test evaluation.
set -euo pipefail
cd "$(dirname "$0")/.."
for f in data/downloads/gemma-2-2b-it/model.safetensors data/downloads/gemma-scope-2b-pt-mlp-16k/layer_25/params.npz \
         data/downloads/mmlu/test/abstract_algebra_test.csv data/downloads/alpaca_eval/alpaca_eval.json; do
  [ -s "$f" ] || { echo "missing $f -- run scripts/download.sh first (needs internet)"; exit 1; }
done
bash scripts/method.sh
bash scripts/baseline.sh
bash scripts/evaluate.sh
