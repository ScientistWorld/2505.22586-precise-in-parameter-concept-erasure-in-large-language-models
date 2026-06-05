#!/bin/bash
set -euo pipefail

uv pip install --system \
  --index-url https://download.pytorch.org/whl/cu121 \
  torch

uv pip install --system \
  transformers==4.52.4 \
  safetensors==0.5.3 \
  tqdm==4.67.1 \
  numpy==2.2.6
