#!/bin/bash
set -euo pipefail

cd /home/user

FINAL_ARTIFACT_DIR="${FINAL_ARTIFACT_DIR:-artifacts/hp_candidate_grid/tau0.75_mu10}"

bash scripts/evaluate_train.sh "$FINAL_ARTIFACT_DIR"
bash scripts/evaluate_test.sh "$FINAL_ARTIFACT_DIR"
