#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/download.sh

rm -rf artifacts/hp_full_grid
mkdir -p artifacts/hp_full_grid

baseline_dir="artifacts/hp_full_grid/baseline_base"
mkdir -p "$baseline_dir"
echo "=== Running shared baseline once ==="
LIMIT="${LIMIT:-50}" \
  LAYERS="${LAYERS:-4,8,10}" \
  VOCAB_TOP_K="${VOCAB_TOP_K:-200}" \
  MAX_FEATURES_PER_LAYER="${MAX_FEATURES_PER_LAYER:-3}" \
  MIN_CUDA_FREE_GB="${MIN_CUDA_FREE_GB:-2.0}" \
  OUTPUT_DIR="$baseline_dir" \
  bash scripts/baseline.sh

for tau in 0.55 0.65 0.75; do
  for mu in 8 12 16; do
    name="tau${tau}_mu${mu}"
    echo "=== Running full ${name} with concept-name-prioritized VocabProj ==="
    out_dir="artifacts/hp_full_grid/${name}"
    mkdir -p "$out_dir"
    cp "${baseline_dir}/baseline_predictions.json" "${out_dir}/baseline_predictions.json"
    LIMIT="${LIMIT:-50}" \
      TAU="$tau" \
      MU="$mu" \
      LAYERS="${LAYERS:-4,8,10}" \
      VOCAB_TOP_K="${VOCAB_TOP_K:-200}" \
      MAX_FEATURES_PER_LAYER="${MAX_FEATURES_PER_LAYER:-3}" \
      MIN_CUDA_FREE_GB="${MIN_CUDA_FREE_GB:-2.0}" \
      OUTPUT_DIR="$out_dir" \
      bash scripts/method.sh pisces
    bash scripts/evaluate.sh "$out_dir"
    cp scoring/scores.json "${out_dir}/scores.json"
  done
done

python eval/select_best.py --grid-dir artifacts/hp_full_grid --output scoring/scores.json
python validate.py --compare
