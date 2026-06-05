#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/download.sh

rm -rf artifacts/hp_grid
mkdir -p artifacts/hp_grid

for tau in 0.90 0.97; do
  for mu in 0.25 0.5 1.0; do
    name="tau${tau}_mu${mu}"
    echo "=== Running ${name} ==="
    LIMIT="${LIMIT:-10}" \
      TAU="$tau" \
      MU="$mu" \
      LAYERS="${LAYERS:-4,8}" \
      MAX_FEATURES_PER_LAYER="${MAX_FEATURES_PER_LAYER:-1}" \
      MIN_CUDA_FREE_GB="${MIN_CUDA_FREE_GB:-2.0}" \
      OUTPUT_DIR="artifacts/hp_grid/${name}" \
      bash scripts/reproduce.sh
    cp scoring/scores.json "artifacts/hp_grid/${name}/scores.json"
  done
done

python eval/select_best.py --grid-dir artifacts/hp_grid --output scoring/scores.json
python validate.py --compare
