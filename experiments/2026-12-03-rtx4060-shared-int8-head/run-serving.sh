#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
mkdir -p "$1"
out=$(realpath "$1")
old="$src/../2026-12-03-rtx4060-lm-head-int8"
threshold="$src/../2026-12-03-rtx4060-int8-head-rows12"
online="$src/../2026-12-03-rtx4060-int8-head-serving"
mixed="$src/../2026-12-03-rtx4060-int8-head-mixed"
export PYTHONPATH="$src:$old:$threshold:$online:$mixed${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export HEAD_VLLM_CACHE_ROOT="$out/cache-separate/vllm"
export HEAD_INDUCTOR_CACHE_DIR="$out/cache-separate/inductor"
unset HEAD_KV_CACHE_BYTES
server_pid=
stop() {
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" || true
    server_pid=
  fi
}
trap stop EXIT
for mode in separate shared exact; do
  dir="$out/$mode"
  mkdir -p "$dir"
  if [[ -f "$dir/results.json.gz" ]] &&
      gzip -dc "$dir/results.json.gz" | jq -e 'length == 3' >/dev/null; then
    continue
  fi
  if curl -fsS http://127.0.0.1:8127/health > /dev/null 2>&1; then
    echo "Port 8127 is already serving" >&2
    exit 1
  fi
  if [[ "$mode" == separate ]]; then
    bash "$threshold/serve.sh" "$dir" &
  else
    (
      cd "$dir"
      export HEAD_EXPERIMENT_COUNTS="$dir/heads.bin"
      export HEAD_EXPERIMENT_VARIANT="$mode"
      export VLLM_CACHE_ROOT="$out/cache-$mode/vllm"
      export TORCHINDUCTOR_CACHE_DIR="$out/cache-$mode/inductor"
      exec uv run --no-project --python "$venv/bin/python" "$venv/bin/vllm" serve "$model" \
        --served-model-name qwen3 --host 127.0.0.1 --port 8127 --max-model-len 2048 \
        --max-num-seqs 12 --max-num-batched-tokens 1024 --gpu-memory-utilization 0.64 \
        --no-enable-prefix-caching --attention-backend FLASH_ATTN \
        --worker-cls serve_shared.SharedServingWorker > server.log 2>&1
    ) &
  fi
  server_pid=$!
  for ((attempt=0; attempt<150; attempt++)); do
    if curl -fsS http://127.0.0.1:8127/health >/dev/null 2>&1; then break; fi
    kill -0 "$server_pid"
    sleep 1
  done
  curl -fsS http://127.0.0.1:8127/health >/dev/null
  uv run --no-project --python "$venv/bin/python" "$venv/bin/python" "$src/replay_shared.py" \
    "$dir" > "$dir/replay.log" 2>&1
  stop
done
