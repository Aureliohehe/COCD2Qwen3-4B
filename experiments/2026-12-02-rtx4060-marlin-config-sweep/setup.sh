#!/usr/bin/env bash
set -euo pipefail
out=$(realpath "$1")
repo=${VLLM_SOURCE:-/root/infra/vllm-qwen3-4B-AWQ}
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
site=$(find "$venv/lib" -maxdepth 2 -name site-packages -print -quit)
export MARLIN_PROBE_LIBRARY="$site/vllm/_C_stable_libtorch.abi3.so"
cpp_include="$site/torch/include"
g++ -std=c++17 -O2 -fPIC -shared -I"$repo/csrc" -I"$cpp_include" \
  "$out/dispatch_probe.cpp" -ldl -o "$out/dispatch_probe.so"
export LD_PRELOAD="$out/dispatch_probe.so"
export PATH="$venv/bin:$PATH"
export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export VLLM_CACHE_ROOT="$out/cache/vllm" TRITON_CACHE_DIR="$out/cache/triton"
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
cd "$out"
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" "$out/capture_shapes.py" "$model" "$out" > "$out/capture.log" 2>&1
