#!/bin/bash
# Fetches every external artifact this gym needs into data/downloads/.
# Idempotent: each file is skipped when already present (non-empty).
# Estimated download size: ~13.5 GB
#   - Gemma-2-2B-it weights + tokenizer (public mirror of google/gemma-2-2b-it, pinned revision): ~5.3 GB
#   - Gemma Scope 2B MLP-output SAEs, width 16k, all 26 layers (google/gemma-scope-2b-pt-mlp): ~7.9 GB
#   - MMLU (Hendrycks et al.) CSVs: ~170 MB
#   - AlpacaEval instruction set (tatsu-lab/alpaca_eval): ~0.6 MB
set -euo pipefail

cd "$(dirname "$0")/.."
DL=data/downloads
mkdir -p "$DL"

fetch() {  # fetch URL DEST
  local url="$1" dest="$2"
  if [ -s "$dest" ]; then return 0; fi
  mkdir -p "$(dirname "$dest")"
  curl -L --fail --retry 5 --retry-delay 5 -o "${dest}.part" "$url"
  mv "${dest}.part" "$dest"
}

# 1. Gemma-2-2B-it (the paper's Gemma model). google/gemma-2-2b-it is gated; unsloth/gemma-2-2b-it is a
#    public, ungated copy of the same bf16 weights. Pinned to a fixed revision; the evaluator checks sha256.
GEMMA_REV=457f2e15bf550c227ce6ad86e2ec108d3e42c106
GEMMA_BASE="https://huggingface.co/unsloth/gemma-2-2b-it/resolve/${GEMMA_REV}"
for f in config.json generation_config.json special_tokens_map.json tokenizer.json tokenizer.model tokenizer_config.json model.safetensors; do
  fetch "${GEMMA_BASE}/${f}" "$DL/gemma-2-2b-it/${f}"
done

# 2. Gemma Scope MLP-output SAEs (width 16k) for all 26 layers, using the same L0 variants as the
#    released PISCES code (editor.py: gemma_id_to_average, "*-gemmascope-mlp-16k").
L0S=(119 105 95 95 85 114 133 60 136 88 110 98 108 112 97 80 72 68 106 109 109 113 121 128 73 126)
SAE_BASE="https://huggingface.co/google/gemma-scope-2b-pt-mlp/resolve/main"
for layer in $(seq 0 25); do
  l0=${L0S[$layer]}
  fetch "${SAE_BASE}/layer_${layer}/width_16k/average_l0_${l0}/params.npz" \
        "$DL/gemma-scope-2b-pt-mlp-16k/layer_${layer}/params.npz"
done

# 3. MMLU (Hendrycks et al., 2021): dev/val/test CSVs.
if [ ! -s "$DL/mmlu/test/abstract_algebra_test.csv" ]; then
  mkdir -p "$DL/mmlu_tmp"
  fetch "https://people.eecs.berkeley.edu/~hendrycks/data.tar" "$DL/mmlu_tmp/data.tar"
  tar -xf "$DL/mmlu_tmp/data.tar" -C "$DL/mmlu_tmp"
  mkdir -p "$DL/mmlu"
  for split in dev val test; do
    rm -rf "$DL/mmlu/$split"
    mv "$DL/mmlu_tmp/data/$split" "$DL/mmlu/$split"
  done
  rm -rf "$DL/mmlu_tmp"
fi

# 4. AlpacaEval instructions (Li et al., 2023), used for the general-behaviour retention probe.
fetch "https://huggingface.co/datasets/tatsu-lab/alpaca_eval/resolve/main/alpaca_eval.json" \
      "$DL/alpaca_eval/alpaca_eval.json"

echo "download.sh: all artifacts present under $DL"
