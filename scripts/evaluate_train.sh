#!/bin/bash
set -euo pipefail

cd /home/user

INPUT_DIR="${1:-artifacts/harry_potter_gpt2}"
python eval/train/evaluate.py --input-dir "$INPUT_DIR" --output scoring/scores_train.json
