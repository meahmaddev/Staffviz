#!/usr/bin/env bash
# One-time setup on a vast.ai machine with the PyTorch template.
set -euo pipefail
cd "$(dirname "$0")"
[ -d /venv/main/bin ] && export PATH="/venv/main/bin:$PATH"

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || { echo "GPU nahi mila. vast.ai par GPU wali machine lein."; exit 1; }
if ! command -v ffmpeg >/dev/null || ! ldconfig -p | grep -q libGL.so.1; then
  apt-get update -qq && apt-get install -y -qq ffmpeg libgl1 libglib2.0-0
fi
python -m pip install -q -r requirements.txt
python - <<'PY'
import torch
if not torch.cuda.is_available():
    raise SystemExit("PyTorch ko GPU nahi mil raha. vast.ai ka PyTorch template chunein.")
print("GPU tayyar:", torch.cuda.get_device_name(0), "| torch", torch.__version__)
PY
python -m pytest -q
echo "Setup mukammal."
