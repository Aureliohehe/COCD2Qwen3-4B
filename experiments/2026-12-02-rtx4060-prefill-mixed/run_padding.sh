#!/usr/bin/env bash
set -euo pipefail
out=$(realpath "$1")
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
site=$(find "$venv/lib" -maxdepth 2 -name site-packages -print -quit)
bindings=${CUPTI_BINDINGS:-$out/cupti-bindings}
export PATH="$venv/bin:$PATH" PYTHONPATH="$bindings${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$site/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$out/padding"
cd "$out/padding"
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" "$out/padding.py" "$out/padding" > run.log 2>&1
