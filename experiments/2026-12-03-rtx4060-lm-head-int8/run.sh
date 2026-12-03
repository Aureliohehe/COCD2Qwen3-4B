#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
out=$1
mkdir -p "$out"
out=$(realpath "$out")
site=$(find "$venv/lib" -maxdepth 2 -name site-packages -print -quit)
cd "$out"
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export PYTHONPATH="${CUPTI_BINDINGS:-$out/cupti-bindings}${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$site/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1
export VLLM_CACHE_ROOT="$out/cache/vllm" TORCHINDUCTOR_CACHE_DIR="$out/cache/inductor"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,clocks.current.sm \
  --format=csv,nounits -lms 500 > "$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
run=(uv run --no-project --python "$venv/bin/python" "$venv/bin/python")
if [[ ! -s "$out/capture/hidden.safetensors" ]]; then
  mkdir -p "$out/capture"
  "${run[@]}" "$src/capture.py" "$model" "$out/capture/hidden.safetensors" > "$out/capture/run.log" 2>&1
fi
"${run[@]}" "$src/benchmark.py" "$model" "$out/capture/hidden.safetensors" "$out/kernel" > "$out/kernel.log" 2>&1
