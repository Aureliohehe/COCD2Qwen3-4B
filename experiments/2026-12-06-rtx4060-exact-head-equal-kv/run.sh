#!/usr/bin/env bash
set -euo pipefail

experiments=${QWEN3_EXPERIMENTS_DIR:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)}
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
shared="$experiments/2026-12-03-rtx4060-shared-int8-head"
threshold="$experiments/2026-12-03-rtx4060-int8-head-rows12"
out=$(realpath -m "$1")
mkdir -p "$out"
export PYTHONPATH="$shared:$threshold:$experiments/2026-12-03-rtx4060-lm-head-int8:$experiments/2026-12-03-rtx4060-int8-head-serving:$experiments/2026-12-03-rtx4060-int8-head-mixed${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HEAD_KV_CACHE_BYTES=$((152 * 9 * 1024 * 1024))
export HEAD_VLLM_CACHE_ROOT="$out/cache/separate/vllm"
export HEAD_INDUCTOR_CACHE_DIR="$out/cache/separate/inductor"
py=(uv run --no-project --python "$venv/bin/python" "$venv/bin/python")
server_pid=

stop() {
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" || true
    server_pid=
  fi
}
trap stop EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

nvidia-smi > "$out/gpu.txt"
"${py[@]}" -P -c 'from vllm._version import __version__, __commit_id__; print(__version__, __commit_id__)' > "$out/vllm-version.txt"
for pair in 1 2; do
  modes=(separate exact)
  if [[ "$pair" == 2 ]]; then
    modes=(exact separate)
  fi
  for mode in "${modes[@]}"; do
    dir="$out/pair-$pair/$mode"
    if [[ -f "$dir/complete" ]]; then
      continue
    fi
    mkdir -p "$dir"
    if curl -fsS http://127.0.0.1:8127/health >/dev/null 2>&1; then
      echo 'Port 8127 is already serving' >&2
      exit 1
    fi
    echo "Starting pair $pair, $mode"
    if [[ "$mode" == separate ]]; then
      VLLM_BENCH_MODEL="$model" bash "$threshold/serve.sh" "$dir" &
    else
      (
        cd "$dir"
        export HEAD_EXPERIMENT_COUNTS="$dir/heads.bin" HEAD_EXPERIMENT_VARIANT=exact
        export VLLM_CACHE_ROOT="$out/cache/exact/vllm"
        export TORCHINDUCTOR_CACHE_DIR="$out/cache/exact/inductor"
        exec uv run --no-project --python "$venv/bin/python" "$venv/bin/vllm" serve "$model" \
          --served-model-name qwen3 --host 127.0.0.1 --port 8127 --max-model-len 2048 \
          --max-num-seqs 12 --max-num-batched-tokens 1024 --gpu-memory-utilization 0.64 \
          --no-enable-prefix-caching --attention-backend FLASH_ATTN \
          --kv-cache-memory-bytes "$HEAD_KV_CACHE_BYTES" \
          --worker-cls serve_shared.SharedServingWorker > server.log 2>&1
      ) &
    fi
    server_pid=$!
    for ((attempt=0; attempt<300; attempt++)); do
      if curl -fsS http://127.0.0.1:8127/health >/dev/null 2>&1; then break; fi
      kill -0 "$server_pid"
      sleep 1
    done
    curl -fsS http://127.0.0.1:8127/health >/dev/null
    rg -F 'GPU KV cache size:' "$dir/server.log" | tail -1 | rg -F '9,728 tokens'
    "${py[@]}" "$shared/replay_shared.py" "$dir" > "$dir/replay.log" 2>&1
    stop
    touch "$dir/complete"
    cat "$dir/replay.log"
  done
done
