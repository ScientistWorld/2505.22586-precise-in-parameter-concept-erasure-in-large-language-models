#!/bin/bash
# Held-out TEST evaluation. Scores every method directory under outputs/ (plus the unedited model)
# by loading its parameter edits into Gemma-2-2B-it and recomputing all metrics -> scoring/scores_test.json.
# Needs a GPU (about 5 minutes per method). Takes no arguments.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
rm -f scoring/scores_test.json
python eval/test/evaluate.py --outputs-dir outputs --output scoring/scores_test.json
