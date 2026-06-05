#!/bin/bash
set -euo pipefail

cd /home/user

METHOD="${1:-pisces}"
CONCEPT="${CONCEPT:-Harry Potter}"
LIMIT="${LIMIT:-25}"
OUTPUT_DIR="${OUTPUT_DIR:-artifacts/harry_potter_gpt2}"
LAYERS="${LAYERS:-4,8,10}"

python method/run_pisces.py \
  --method "$METHOD" \
  --concept "$CONCEPT" \
  --limit "$LIMIT" \
  --layers "$LAYERS" \
  --output-dir "$OUTPUT_DIR"
