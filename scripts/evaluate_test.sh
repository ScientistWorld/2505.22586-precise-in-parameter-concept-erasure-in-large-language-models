#!/bin/bash
set -euo pipefail

cd /home/user

INPUT_DIR="${1:-artifacts/harry_potter_gpt2}"
python eval/test/evaluate.py --input-dir "$INPUT_DIR" --output scoring/scores_test.json --train-scores scoring/scores_train.json
