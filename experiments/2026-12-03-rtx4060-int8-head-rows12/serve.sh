#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
out=$1
port=${2:-8127}
mkdir -p "$out"
out=$(realpath "$out")
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HEAD_EXPERIMENT_GATE="$out/gate.bin" HEAD_EXPERIMENT_COUNTS="$out/heads.bin"
export PYTHONPATH="$src:$src/../2026-12-03-rtx4060-int8-head-serving:$src/../2026-12-03-rtx4060-lm-head-int8${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_CACHE_ROOT="${HEAD_VLLM_CACHE_ROOT:-$out/cache/vllm}"
export TORCHINDUCTOR_CACHE_DIR="${HEAD_INDUCTOR_CACHE_DIR:-$out/cache/inductor}"
args=()
if [[ -n "${HEAD_KV_CACHE_BYTES:-}" ]]; then
  args+=(--kv-cache-memory-bytes "$HEAD_KV_CACHE_BYTES")
fi
cd "$out"
exec uv run --no-project --python "$venv/bin/python" "$venv/bin/vllm" serve "$model" \
  --served-model-name qwen3 --host 127.0.0.1 --port "$port" --max-model-len 2048 \
  --max-num-seqs 12 --max-num-batched-tokens 1024 --gpu-memory-utilization 0.64 \
  --no-enable-prefix-caching --attention-backend FLASH_ATTN \
  --worker-cls threshold_worker.ThresholdWorker "${args[@]}" > server.log 2>&1
