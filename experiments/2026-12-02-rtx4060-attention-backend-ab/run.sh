#!/usr/bin/env bash
set -euo pipefail

root=$(realpath "${1:-.}")
vllm_env=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
export PATH="$vllm_env/bin:$PATH"
export HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT="$root/vllm-cache"
export TRITON_CACHE_DIR="$root/triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$root/inductor-cache"
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}

run_backend() (
  local pair=$1
  local backend=$2
  local -a extra=()
  local -a cases=(
    --case b2_k3584=2*1@3584 --case b2_k512=2*1@512
    --case b1_k3584=1@3584 --case b1_k512=1@512
  )
  local dir="$root/pair-$pair/$backend"
  mkdir -p "$dir"
  cd "$dir"
  if [[ $pair == 2 ]]; then
    cases=(
      --case b1_k512=1@512 --case b1_k3584=1@3584
      --case b2_k512=2*1@512 --case b2_k3584=2*1@3584
    )
  fi
  if [[ $pair == 3 ]]; then
    extra=(--profile-dir trace)
  fi
  printf '%s pair=%s backend=%s\n' "$(date -Is)" "$pair" "$backend"
  nvidia-smi --query-gpu=timestamp,memory.used,memory.free,utilization.gpu,temperature.gpu,clocks.current.sm \
    --format=csv,nounits -lms 500 > gpu.csv &
  local monitor=$!
  trap 'kill "$monitor" 2>/dev/null || true' EXIT
  uv run --no-project --python "$vllm_env/bin/python" "$vllm_env/bin/vllm" bench forward \
    --model "$model" --load-format safetensors --max-model-len 4096 --max-num-seqs 2 \
    --gpu-memory-utilization 0.65 --attention-backend "$backend" --kv-len-jitter 0 \
    "${cases[@]}" --iters 30 --samples 5 --output-json forward.json "${extra[@]}" \
    > run.log 2>&1
)

if [[ $# -eq 3 ]]; then
  run_backend "$2" "$3"
else
  run_backend 1 FLASH_ATTN
  run_backend 1 TRITON_ATTN
  run_backend 2 TRITON_ATTN
  run_backend 2 FLASH_ATTN
  run_backend 3 FLASH_ATTN
  run_backend 3 TRITON_ATTN
fi
