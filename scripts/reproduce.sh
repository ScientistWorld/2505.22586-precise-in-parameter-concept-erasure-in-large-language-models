#!/bin/bash
set -euo pipefail

cd /home/user

CONCEPT="${CONCEPT:-Harry Potter}"
LIMIT="${LIMIT:-25}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/harry_potter_gpt2}"
LAYERS="${LAYERS:-4,8,10}"

mkdir -p "$OUTPUT_DIR"

python method/run_pisces.py \
  --method baseline \
  --concept "$CONCEPT" \
  --limit "$LIMIT" \
  --layers "$LAYERS" \
  --output-dir "$OUTPUT_DIR"

python method/run_pisces.py \
  --method pisces \
  --concept "$CONCEPT" \
  --limit "$LIMIT" \
  --layers "$LAYERS" \
  --output-dir "$OUTPUT_DIR"

bash scripts/evaluate.sh "$OUTPUT_DIR"
