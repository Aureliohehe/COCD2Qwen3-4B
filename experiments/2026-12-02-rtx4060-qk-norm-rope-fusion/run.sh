#!/usr/bin/env bash
set -euo pipefail

root=$(realpath "$1")
phase=$2
vllm_env=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
export PATH="$vllm_env/bin:$PATH"
export HF_HUB_OFFLINE=1

run_case() (
  local mode=$1
  local label=$2
  local dir="$root/$label/$mode"
  mkdir -p "$dir"
  cd "$dir"
  export VLLM_CACHE_ROOT="$root/cache/$mode/vllm"
  export TRITON_CACHE_DIR="$root/cache/$mode/triton"
  export TORCHINDUCTOR_CACHE_DIR="$root/cache/$mode/inductor"
  if [[ $phase == probe ]]; then
    export VLLM_LOGGING_LEVEL=DEBUG
  fi
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,clocks.current.sm \
    --format=csv,nounits -lms 500 > gpu.csv &
  local monitor=$!
  trap 'kill "$monitor" 2>/dev/null || true' EXIT
  printf '%s %s %s\n' "$(date -Is)" "$label" "$mode"
  uv run --no-project --python "$vllm_env/bin/python" "$vllm_env/bin/python" \
    "$root/probe.py" "$dir" "$mode" "$phase" "$model" > run.log 2>&1
)

case "$phase" in
  probe)
    run_case off probe
    run_case on probe
    ;;
  timing)
    run_case off pair-1
    run_case on pair-1
    run_case on pair-2
    run_case off pair-2
    run_case off pair-3
    run_case on pair-3
    ;;
  *) exit 2 ;;
esac
