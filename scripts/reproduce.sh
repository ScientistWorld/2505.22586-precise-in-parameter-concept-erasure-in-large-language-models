#!/bin/bash
set -euo pipefail

cd /home/user

CONCEPT="${CONCEPT:-Harry Potter}"
LIMIT="${LIMIT:-25}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/harry_potter_gpt2}"
LAYERS="${LAYERS:-4,8,10}"
TAU="${TAU:-0.8}"
MU="${MU:-4}"
VOCAB_TOP_K="${VOCAB_TOP_K:-120}"
MIN_MATCHES="${MIN_MATCHES:-1}"
MAX_FEATURES_PER_LAYER="${MAX_FEATURES_PER_LAYER:-2}"

mkdir -p "$OUTPUT_DIR"

python method/run_pisces.py \
  --method baseline \
  --concept "$CONCEPT" \
  --limit "$LIMIT" \
  --layers "$LAYERS" \
  --tau "$TAU" \
  --mu "$MU" \
  --vocab-top-k "$VOCAB_TOP_K" \
  --min-matches "$MIN_MATCHES" \
  --max-features-per-layer "$MAX_FEATURES_PER_LAYER" \
  --output-dir "$OUTPUT_DIR"

python method/run_pisces.py \
  --method pisces \
  --concept "$CONCEPT" \
  --limit "$LIMIT" \
  --layers "$LAYERS" \
  --tau "$TAU" \
  --mu "$MU" \
  --vocab-top-k "$VOCAB_TOP_K" \
  --min-matches "$MIN_MATCHES" \
  --max-features-per-layer "$MAX_FEATURES_PER_LAYER" \
  --output-dir "$OUTPUT_DIR"

bash scripts/evaluate.sh "$OUTPUT_DIR"
