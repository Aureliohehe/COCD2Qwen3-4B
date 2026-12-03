#!/usr/bin/env bash
set -euo pipefail
out=$(realpath "$1")
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
mkdir -p "$out/native"
export PATH="$venv/bin:$PATH"
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_CACHE_ROOT="$out/cache/vllm"
export TRITON_CACHE_DIR="$out/cache/triton" TORCHINDUCTOR_CACHE_DIR="$out/cache/inductor"
cd "$out/native"
nvidia-smi --query-gpu=timestamp,utilization.gpu,temperature.gpu,clocks.current.sm,clocks.current.memory \
  --format=csv,nounits -lms 500 > gpu.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" "$out/native.py" "$out/native" "$model" > run.log 2>&1
gzip -f p*.trace.json
