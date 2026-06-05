#!/bin/bash
# Estimated download size: about 750 MB.
# Disk usage after download: about 750 MB under data/downloads/.
set -euo pipefail

cd /home/user

mkdir -p data/downloads/gpt2

GPT2_BASE="https://huggingface.co/gpt2/resolve/main"
for file in config.json generation_config.json tokenizer_config.json vocab.json merges.txt tokenizer.json model.safetensors; do
  if [ ! -s "data/downloads/gpt2/${file}" ]; then
    curl -L --fail --retry 3 "${GPT2_BASE}/${file}" -o "data/downloads/gpt2/${file}"
  fi
done

SAE_BASE="https://huggingface.co/anhtu77/sae-topk-32-gpt2-small/resolve/main"
for layer in 4 8 10; do
  dir="data/downloads/sae-topk-32-gpt2-small/blocks.${layer}.hook_mlp_out"
  mkdir -p "$dir"
  if [ ! -s "${dir}/cfg.json" ]; then
    curl -L --fail --retry 3 "${SAE_BASE}/blocks.${layer}.hook_mlp_out/cfg.json" -o "${dir}/cfg.json"
  fi
  if [ ! -s "${dir}/sae_weights.safetensors" ]; then
    curl -L --fail --retry 3 "${SAE_BASE}/blocks.${layer}.hook_mlp_out/sae_weights.safetensors" -o "${dir}/sae_weights.safetensors"
  fi
done
