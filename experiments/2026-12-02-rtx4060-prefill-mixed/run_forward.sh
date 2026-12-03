#!/usr/bin/env bash
set -euo pipefail
out=$(realpath "$1")
phase=${2:-scan}
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
run_dir="$out/$phase"
mkdir -p "$run_dir"
export PATH="$venv/bin:$PATH"
export HF_HUB_OFFLINE=1 VLLM_CACHE_ROOT="$out/cache/vllm"
export TRITON_CACHE_DIR="$out/cache/triton" TORCHINDUCTOR_CACHE_DIR="$out/cache/inductor"
cd "$run_dir"

case "$phase" in
  scan)
    cases=(
      p63=63 p64=64 p65=65 p127=127 p128=128 p129=129
      p512=512 p2048=2048 p3584=3584
      mix63=62,1@2048 mix64=63,1@2048 mix65=64,1@2048
      mix127=126,1@2048 mix128=127,1@2048 mix129=128,1@2048
      mix512=511,1@2048 mix2048=2047,1@2048 mix3584=3583,1@2048
      chunk512=512@2048c mixed_chunk512=511@2048c,1@2048
    )
    ;;
  confirm)
    cases=(
      mix129=128,1@2048 mix128=127,1@2048 p129=129 p128=128
      mix65=64,1@2048 mix64=63,1@2048 p65=65 p64=64
      p64_again=64 p65_again=65 mix64_again=63,1@2048 mix65_again=64,1@2048
      p128_again=128 p129_again=129 mix128_again=127,1@2048 mix129_again=128,1@2048
    )
    ;;
  *) exit 2 ;;
esac
args=()
for shape in "${cases[@]}"; do args+=(--case "$shape"); done
nvidia-smi --query-gpu=timestamp,memory.used,memory.free,utilization.gpu,temperature.gpu,clocks.current.sm,clocks.current.memory \
  --format=csv,nounits -lms 500 > gpu.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
uv run --no-project --python "$venv/bin/python" "$venv/bin/vllm" bench forward \
  --model "$model" --load-format safetensors \
  --max-model-len 4096 --max-num-seqs 2 --gpu-memory-utilization 0.65 \
  --attention-backend FLASH_ATTN --kv-len-jitter 0 \
  "${args[@]}" --iters 15 --samples 5 --output-json forward.json --profile-dir trace \
  > run.log 2>&1
