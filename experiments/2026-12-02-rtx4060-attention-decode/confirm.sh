#!/usr/bin/env bash
set -euo pipefail
run_dir=$(realpath "${1:-.}")
cd "$run_dir"
vllm_env=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
export PATH="$vllm_env/bin:$PATH"
export HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT="$run_dir/vllm-cache"
export TRITON_CACHE_DIR="$run_dir/triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$run_dir/inductor-cache"
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
nvidia-smi --query-gpu=timestamp,memory.used,memory.free,utilization.gpu,temperature.gpu,clocks.current.sm --format=csv,nounits -lms 500 > gpu.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
uv run --no-project --python "$vllm_env/bin/python" "$vllm_env/bin/vllm" bench forward \
  --model "$model" --load-format safetensors \
  --max-model-len 4096 --max-num-seqs 2 --gpu-memory-utilization 0.65 \
  --attention-backend FLASH_ATTN --kv-len-jitter 0 \
  --case b2_k3584=2*1@3584 --case b1_k3584=1@3584 \
  --case b1_k2048=1@2048 --case b1_k3072=1@3072 \
  --case b2_k2048=2*1@2048 --case b1_k2560=1@2560 \
  --case b1_k512=1@512 --case b2_k512=2*1@512 \
  --case b1_k3584_repeat=1@3584 --case b1_k2048_repeat=1@2048 \
  --iters 30 --samples 5 --output-json forward.json --profile-dir trace \
  > run.log 2>&1
