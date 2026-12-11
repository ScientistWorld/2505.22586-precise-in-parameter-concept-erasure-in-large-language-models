#!/bin/bash
# Visible TRAIN/validation evaluation: same protocol as the test, on QA_train / SimdomQA_train,
# the MMLU validation split, other AlpacaEval instructions and the visible relearning text.
# Scores every method directory under outputs/ (plus the unedited model) -> scoring/scores_train.json.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
rm -f scoring/scores_train.json
python eval/train/evaluate.py --outputs-dir outputs --output scoring/scores_train.json "$@"
