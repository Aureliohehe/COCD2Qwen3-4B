#!/usr/bin/env bash
set -euo pipefail
out=$(realpath "$1")
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
site=$(find "$venv/lib" -maxdepth 2 -name site-packages -print -quit)
export MARLIN_PROBE_LIBRARY="$site/vllm/_C_stable_libtorch.abi3.so"
export LD_PRELOAD="$out/dispatch_probe.so"
export PATH="$venv/bin:$PATH"
export HF_HUB_OFFLINE=1
cd "$out"
nvidia-smi --query-gpu=timestamp,utilization.gpu,temperature.gpu,clocks.current.sm,clocks.current.memory \
  --format=csv,nounits -lms 500 > gpu.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" "$out/benchmark.py" "$out" > "$out/benchmark.log" 2>&1
