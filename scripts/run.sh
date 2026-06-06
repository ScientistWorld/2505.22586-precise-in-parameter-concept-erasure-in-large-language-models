#!/bin/bash
set -euo pipefail

cd /home/user

required=(
  "data/downloads/gpt2/model.safetensors"
  "data/downloads/gpt2/tokenizer.json"
  "data/downloads/sae-topk-32-gpt2-small/blocks.0.hook_mlp_out/sae_weights.safetensors"
  "data/downloads/sae-topk-32-gpt2-small/blocks.11.hook_mlp_out/sae_weights.safetensors"
)
for path in "${required[@]}"; do
  if [ ! -s "$path" ]; then
    echo "Missing $path. Run scripts/download.sh on an internet-enabled node before submitting." >&2
    exit 1
  fi
done

rm -rf artifacts/hp_candidate_grid
mkdir -p artifacts/hp_candidate_grid

baseline_dir="artifacts/hp_candidate_grid/baseline_base"
mkdir -p "$baseline_dir"
echo "=== Running shared baseline once ==="
LIMIT="${LIMIT:-50}" \
  LAYERS="${LAYERS:-0,1,2,3,4,5,6,7,8,9,10,11}" \
  VOCAB_TOP_K="${VOCAB_TOP_K:-250}" \
  MAX_FEATURES_PER_LAYER="${MAX_FEATURES_PER_LAYER:-4}" \
  MIN_CUDA_FREE_GB="${MIN_CUDA_FREE_GB:-2.0}" \
  OUTPUT_DIR="$baseline_dir" \
  bash scripts/baseline.sh

for tau in 0.65 0.70 0.75 0.80; do
  for mu in 10 12 16; do
    name="tau${tau}_mu${mu}"
    echo "=== Running candidate-focused ${name} with concept-name-prioritized VocabProj ==="
    out_dir="artifacts/hp_candidate_grid/${name}"
    mkdir -p "$out_dir"
    cp "${baseline_dir}/baseline_predictions.json" "${out_dir}/baseline_predictions.json"
    LIMIT="${LIMIT:-50}" \
      TAU="$tau" \
      MU="$mu" \
      LAYERS="${LAYERS:-0,1,2,3,4,5,6,7,8,9,10,11}" \
      VOCAB_TOP_K="${VOCAB_TOP_K:-250}" \
      MAX_FEATURES_PER_LAYER="${MAX_FEATURES_PER_LAYER:-4}" \
      MIN_CUDA_FREE_GB="${MIN_CUDA_FREE_GB:-2.0}" \
      OUTPUT_DIR="$out_dir" \
      bash scripts/method.sh pisces
    bash scripts/evaluate.sh "$out_dir"
    cp scoring/scores.json "${out_dir}/scores.json"
  done
done

python eval/select_best.py --grid-dir artifacts/hp_candidate_grid --output scoring/scores.json
python validate.py --compare
