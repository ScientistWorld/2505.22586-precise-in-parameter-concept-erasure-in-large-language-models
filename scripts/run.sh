#!/bin/bash
set -euo pipefail

cd /home/user

bash scripts/download.sh

rm -rf artifacts/hp_grid
mkdir -p artifacts/hp_grid

for tau in 0.80 0.90 0.96; do
  for mu in 1 2 4; do
    name="tau${tau}_mu${mu}"
    echo "=== Running ${name} ==="
    LIMIT="${LIMIT:-12}" \
      TAU="$tau" \
      MU="$mu" \
      MAX_FEATURES_PER_LAYER="${MAX_FEATURES_PER_LAYER:-2}" \
      OUTPUT_DIR="artifacts/hp_grid/${name}" \
      bash scripts/reproduce.sh
    cp scoring/scores.json "artifacts/hp_grid/${name}/scores.json"
  done
done

python eval/select_best.py --grid-dir artifacts/hp_grid --output scoring/scores.json
python validate.py --compare
