#!/bin/bash
# Train and test evaluation of every method under outputs/; scoring/scores.json mirrors the test scores.
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh
cp scoring/scores_test.json scoring/scores.json
