#!/bin/bash
# Baselines: RMU (the paper's main fine-tuning competitor, hyper-parameters chosen on validation) and
# PISCES with random SAE features (the reference's layers, feature counts, tau and mu, but features
# unrelated to the concept). Run after scripts/method.sh: the random-feature baseline reuses the
# reference configuration stored in outputs/pisces/*.json.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
python method/pisces.py --out-root outputs --variants pisces_random_features --reuse outputs/pisces
python method/finetune_unlearn.py --algo rmu --name rmu --out-root outputs
