#!/bin/bash
# Baselines: RMU (the paper's main fine-tuning competitor) and PISCES with random SAE features
# (same layers, counts and strengths as the reference, but features unrelated to the concept).
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
python method/pisces.py --out-root outputs --variants pisces_random_features
python method/finetune_unlearn.py --algo rmu --name rmu --out-root outputs
