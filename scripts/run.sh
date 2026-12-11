#!/bin/bash
# End-to-end reproduction of the stored reference scores (1 GPU, ~2 h):
#   PISCES (scripts/method.sh) + baselines (scripts/baseline.sh) -> outputs/
#   train and hidden-test scoring of every method under outputs/ -> scoring/scores_{train,test}.json
# The hardening audit (variants, shortcuts, bootstrap) is hardening/run_audit.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
nvidia-smi || true
bash scripts/reproduce.sh
