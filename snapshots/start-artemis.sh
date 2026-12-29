#!/bin/bash
set -euo pipefail
docker stop vllm
docker rm -f artemis >/dev/null 2>&1 || true
docker run -d --name artemis --gpus all -p 8000:8000 \
  -v "$HOME/models:/models" \
  ghcr.io/ggml-org/llama.cpp:server-cuda13 \
  --model /models/Artemis-31B-v1.2-Q5_K_M.gguf \
  --host 0.0.0.0 \
  --port 8000 \
  -ngl 99 \
  -c 8192 \
  --jinja \
  --reasoning off \
  --cache-type-k q8_0 \
  --cache-type-v q8_0
echo STARTED
