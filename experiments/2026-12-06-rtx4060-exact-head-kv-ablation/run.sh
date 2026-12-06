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

if [[ ! -f "$out/vllm-version.txt" ]]; then
  "${py[@]}" -P -c 'from vllm._version import __version__, __commit_id__; print(__version__, __commit_id__)' > "$out/vllm-version.txt"
fi
cat > "$out/orders.tsv" <<'EOF'
1	separate-low	exact-low	exact-high
2	exact-low	exact-high	separate-low
3	exact-high	separate-low	exact-low
EOF
while IFS=$'\t' read -r group first second third; do
  for arm in "$first" "$second" "$third"; do
    dir="$out/group-$group/$arm"
    if [[ -f "$dir/complete" ]]; then
      continue
    fi
    mkdir -p "$dir"
    if curl -fsS http://127.0.0.1:8127/health >/dev/null 2>&1; then
      echo 'Port 8127 is already serving' >&2
      exit 1
    fi
    if [[ "$arm" == exact-high ]]; then
      blocks=232
      capacity=14,848
    else
      blocks=152
      capacity=9,728
    fi
    export HEAD_KV_CACHE_BYTES=$((blocks * 9 * 1024 * 1024))
    nvidia-smi --query-gpu=timestamp,name,driver_version,memory.total,memory.used,temperature.gpu,utilization.gpu,power.draw --format=csv > "$dir/gpu-start.csv"
    echo "Starting group $group, $arm"
    if [[ "$arm" == separate-low ]]; then
      VLLM_BENCH_MODEL="$model" bash "$threshold/serve.sh" "$dir" &
    else
      (
        cd "$dir"
        export HEAD_EXPERIMENT_COUNTS="$dir/heads.bin" HEAD_EXPERIMENT_VARIANT=exact
        export VLLM_CACHE_ROOT="$out/cache/$arm/vllm"
        export TORCHINDUCTOR_CACHE_DIR="$out/cache/$arm/inductor"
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
    rg -F 'GPU KV cache size:' "$dir/server.log" | tail -1 | rg -F " $capacity tokens"
    "${py[@]}" "$shared/replay_shared.py" "$dir" > "$dir/replay.log" 2>&1
    stop
    touch "$dir/complete"
    cat "$dir/replay.log"
  done
done < "$out/orders.tsv"
