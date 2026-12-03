#!/usr/bin/env bash
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
out=$1
shift
mkdir -p "$out"
out=$(realpath "$out")
site=$(find "$venv/lib" -maxdepth 2 -name site-packages -print -quit)
export PYTHONPATH="${CUPTI_BINDINGS:-$out/cupti-bindings}${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$site/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export VLLM_USE_TRITON_AWQ=0 TRITON_CACHE_DIR="$out/cache/triton"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,clocks.current.sm,clocks.current.memory \
  --format=csv,nounits -lms 500 > "$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
cd "$script_dir"
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
  benchmark.py "$model" "$out/results.json" "$@" > "$out/run.log" 2>&1
