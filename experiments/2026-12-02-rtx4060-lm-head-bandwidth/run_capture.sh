#!/usr/bin/env bash
set -euo pipefail
root=$(realpath "$1")
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
export PATH="$venv/bin:$PATH"
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_CACHE_ROOT="$root/caches/vllm"
export TRITON_CACHE_DIR="$root/caches/triton" TORCHINDUCTOR_CACHE_DIR="$root/caches/inductor"
cd "$root"
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" "$root/capture.py" "$root" "$model" > capture.log 2>&1
gzip -f batch-*.trace.json
