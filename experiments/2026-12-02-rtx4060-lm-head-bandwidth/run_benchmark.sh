#!/usr/bin/env bash
set -euo pipefail
out=$(realpath "$1")
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
site=$(find "$venv/lib" -maxdepth 2 -name site-packages -print -quit)
binding_dir=${CUPTI_BINDINGS:-$out/cupti-bindings}
export PATH="$venv/bin:$PATH"
export PYTHONPATH="$binding_dir${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$site/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TRITON_CACHE_DIR="$out/caches/triton"
cd "$out"
nvidia-smi --query-gpu=timestamp,utilization.gpu,temperature.gpu,clocks.current.sm,clocks.current.memory \
  --format=csv,nounits -lms 500 > gpu.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
  "${BENCH_SCRIPT:-$out/benchmark.py}" "$out" "$model" "${BENCH_SEED:-0}" > benchmark.log 2>&1
