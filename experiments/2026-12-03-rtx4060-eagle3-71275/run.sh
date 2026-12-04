#!/usr/bin/env bash
set -euo pipefail

src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
hf_hub=${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}
model=${VLLM_BENCH_MODEL:-$hf_hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
draft=${VLLM_BENCH_DRAFT:-$hf_hub/models--AngelSlim--Qwen3-4B_eagle3/snapshots/fd331e59626c8e95c392381a16ee59d518727fbb}
out=$1
mode=$2
shift 2
mkdir -p "$out"
out=$(realpath "$out")

opts=()
script=benchmark.py
case "$mode" in
  base) ;;
  eagle3) opts+=(--draft "$draft") ;;
  mixed-base) script=mixed.py ;;
  mixed-eagle3) script=mixed.py; opts+=(--draft "$draft") ;;
  *) printf 'Unknown mode %s\n' "$mode" >&2; exit 2 ;;
esac

export HF_HUB_OFFLINE=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTHONDONTWRITEBYTECODE=1
export VLLM_CACHE_ROOT="$out/$mode-cache/vllm" TORCHINDUCTOR_CACHE_DIR="$out/$mode-cache/inductor"
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" "$src/$script" \
  "$model" "$out/$mode.json" "${opts[@]}" "$@" > "$out/$mode.log" 2>&1
