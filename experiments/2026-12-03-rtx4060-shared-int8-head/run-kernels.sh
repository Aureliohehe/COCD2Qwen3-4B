#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
out=$1
hidden=$2
mkdir -p "$out"
out=$(realpath "$out")
site=$(find "$venv/lib" -maxdepth 2 -name site-packages -print -quit)
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$src/../2026-12-03-rtx4060-lm-head-int8:${CUPTI_BINDINGS:-$out/cupti-bindings}${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$site/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TRITON_CACHE_DIR="$out/triton"
run=(uv run --no-project --python "$venv/bin/python" "$venv/bin/python")
"${run[@]}" "$src/benchmark.py" "$model" "$hidden" "$out/results.json" > "$out/bench.log" 2>&1
"${run[@]}" "$src/check_lookup.py" "$model" "$out/lookup.json" > "$out/lookup.log" 2>&1
"${run[@]}" "$src/lossless_probe.py" "$model" "$out/lossless.json"
"${run[@]}" "$src/check_exact_lookup.py" "$model" "$out/exact-lookup.json" > "$out/exact-lookup.log" 2>&1
