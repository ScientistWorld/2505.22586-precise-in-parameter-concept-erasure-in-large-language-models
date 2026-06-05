#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/download.sh

LIMIT="${LIMIT:-50}" \
  TAU="${TAU:-0.65}" \
  MU="${MU:-8}" \
  LAYERS="${LAYERS:-4,8,10}" \
  VOCAB_TOP_K="${VOCAB_TOP_K:-200}" \
  MAX_FEATURES_PER_LAYER="${MAX_FEATURES_PER_LAYER:-3}" \
  MIN_CUDA_FREE_GB="${MIN_CUDA_FREE_GB:-2.0}" \
  OUTPUT_DIR="${OUTPUT_DIR:-artifacts/harry_potter_gpt2_full}" \
  bash scripts/reproduce.sh

python validate.py --compare
