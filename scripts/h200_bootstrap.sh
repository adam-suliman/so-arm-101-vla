#!/usr/bin/env bash
set -euo pipefail
umask 077

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_DISABLE_TELEMETRY=1
mkdir -p .cache/bin

if [[ ! -x .cache/bin/uv ]]; then
    archive=.cache/uv-x86_64-unknown-linux-gnu.tar.gz
    curl --fail --silent --show-error --location --retry 3 --output "$archive" \
        https://github.com/astral-sh/uv/releases/download/0.9.26/uv-x86_64-unknown-linux-gnu.tar.gz
    tar -xzf "$archive" --directory .cache/bin --strip-components=1 uv-x86_64-unknown-linux-gnu/uv
fi

uv="$PWD/.cache/bin/uv"
"$uv" python install --no-bin 3.12
if [[ ! -x .venv/bin/python ]]; then
    "$uv" venv --python 3.12 .venv
fi
"$uv" pip install --python .venv/bin/python --torch-backend cu128 \
    'torch==2.11.0' 'torchvision==0.26.0' \
    'lerobot[smolvla,training] @ https://github.com/huggingface/lerobot/archive/dc0cee9c75e3cc684e4756013e214888176f2c15.tar.gz'
"$uv" pip check --python .venv/bin/python
"$uv" pip freeze --python .venv/bin/python > training-environment.txt
CUDA_VISIBLE_DEVICES='' .venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download
import torch

if torch.version.cuda is None:
    raise RuntimeError("The isolated training environment needs a CUDA build of PyTorch")
print(f"PyTorch {torch.__version__} with CUDA {torch.version.cuda}", flush=True)
path = snapshot_download("lerobot/smolvla_base", allow_patterns=["*.json", "*.safetensors"])
with open("base-model.path", "w", encoding="utf-8") as handle:
    handle.write(path + "\n")
print(f"Pretrained checkpoint: {path}")
PY
touch .bootstrap-ready
