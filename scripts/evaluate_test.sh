#!/bin/bash
set -euo pipefail

cd /home/user

INPUT_DIR="${1:-artifacts/hp_candidate_grid/tau0.75_mu10}"
python eval/test/evaluate.py --input-dir "$INPUT_DIR" --output scoring/scores_test.json --train-scores scoring/scores_train.json
