#!/bin/bash
set -euo pipefail
mkdir -p "$HOME/models"
cd "$HOME/models"
if [ -f Artemis-31B-v1.2-Q5_K_M.gguf ]; then
  echo "ALREADY $(stat -c%s Artemis-31B-v1.2-Q5_K_M.gguf)"
fi
nohup curl -L --retry 8 --retry-all-errors -C - -o Artemis-31B-v1.2-Q5_K_M.gguf \
  https://huggingface.co/bartowski/TheDrummer_Artemis-31B-v1.2-GGUF/resolve/main/TheDrummer_Artemis-31B-v1.2-Q5_K_M.gguf \
  > "$HOME/models/download.log" 2>&1 &
echo STARTED
