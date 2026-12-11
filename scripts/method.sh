#!/bin/bash
# Reference method: PISCES on Gemma-2-2B-it -> outputs/pisces/<concept>.safetensors (one edit per concept).
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
python method/pisces.py --out-root outputs --variants pisces
