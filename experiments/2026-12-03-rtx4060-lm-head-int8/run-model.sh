#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
out=$1
mode=$2
shift 2
mkdir -p "$out"
out=$(realpath "$out")
cd "$out"
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONDONTWRITEBYTECODE=1
export VLLM_CACHE_ROOT="$out/../cache-$mode/vllm"
export TORCHINDUCTOR_CACHE_DIR="$out/../cache-$mode/inductor"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,clocks.current.sm \
  --format=csv,nounits -lms 500 > gpu.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" "$src/model_ab.py" \
  "$model" "$out/results.json" "$mode" "$@" > run.log 2>&1
