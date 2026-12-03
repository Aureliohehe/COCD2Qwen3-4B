#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
out=$1
mode=$2
arc=$(realpath "$3")
mkdir -p "$out"
out=$(realpath "$out")
cd "$out"
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$src/../2026-12-03-rtx4060-lm-head-int8${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_CACHE_ROOT="$out/../cache-$mode/vllm" TORCHINDUCTOR_CACHE_DIR="$out/../cache-$mode/inductor"
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" "$src/model_shared.py" \
  "$model" "$out/results.json" "$mode" --arc "$arc" > run.log 2>&1
