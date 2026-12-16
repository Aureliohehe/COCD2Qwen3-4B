#!/usr/bin/env bash
set -euo pipefail
base=$(realpath "$1")
candidate=$(realpath "$2")
model=$(realpath -s "$3")
out=$(realpath -m "$4")
mkdir "$out"
export HF_HUB_OFFLINE=1
export UV_CACHE_DIR="$out/uv-cache"
export VLLM_CACHE_ROOT="$out/vllm-cache"
export TORCHINDUCTOR_CACHE_DIR="$out/inductor"
venv="$candidate/.venv"
py=(uv run --offline --no-project --python "$venv/bin/python" "$venv/bin/python")

git -C "$base" rev-parse HEAD > "$out/base.txt"
git -C "$candidate" rev-parse HEAD > "$out/candidate.txt"
git -C "$candidate" status --short > "$out/candidate-status.txt"

for pair in 1 2 3; do
    case "$pair" in
        1) arms=(fp16 g32 g128) ;;
        2) arms=(g128 g32 fp16) ;;
        3) arms=(g32 fp16 g128) ;;
    esac
    for arm in "${arms[@]}"; do
        worktree="$base"
        quant=()
        case "$arm" in
            g32) quant=(--quantization-config '{"targets":{"lm_head":{"weight":"int8_per_group_32"}}}') ;;
            g128)
                worktree="$candidate"
                quant=(--quantization-config '{"targets":{"lm_head":{"weight":"int8_per_group_128"}}}')
                ;;
        esac
        label="$out/pair-$pair-$arm"
        echo "Running pair $pair, $arm"
        nvidia-smi --query-gpu=timestamp,name,driver_version,memory.used,memory.free,temperature.gpu --format=csv > "$label.gpu.csv"
        (
            cd "$worktree"
            export PYTHONPATH="$worktree"
            expected="$worktree/vllm/__init__.py"
            "${py[@]}" -c 'import sys, vllm; assert vllm.__file__ == sys.argv[1], vllm.__file__' "$expected"
            "${py[@]}" "$venv/bin/vllm" bench forward \
                --model "$model" --load-format auto --dtype float16 \
                --max-model-len 2048 --max-num-seqs 12 --gpu-memory-utilization 0.64 \
                --kv-len-jitter 0 --samples 10 --iters 50 \
                --case 'decode1=1*1@512' --case 'decode8=8*1@512' --case 'prefill=512' \
                "${quant[@]}" --output-json "$label.json"
        ) > "$label.log" 2>&1
    done
done
