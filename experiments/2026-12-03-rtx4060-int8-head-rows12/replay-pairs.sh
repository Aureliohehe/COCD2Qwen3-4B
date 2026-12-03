#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
out=$(realpath "$1")
port=${2:-8127}
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$src/../2026-12-03-rtx4060-int8-head-serving${PYTHONPATH:+:$PYTHONPATH}"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,clocks.current.sm \
  --format=csv,nounits -lms 500 > "$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
for ((attempt=0; attempt<120; attempt++)); do
  if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then break; fi
  sleep 1
done
curl -fsS "http://127.0.0.1:$port/health" >/dev/null
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" "$src/compare.py" \
  "$out" --port "$port" > "$out/replay.log" 2>&1
