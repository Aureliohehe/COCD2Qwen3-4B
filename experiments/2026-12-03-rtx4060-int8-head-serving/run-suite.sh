#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
out=$1
port=${2:-8127}
server_pid=
monitor_pid=
stop() {
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" || true
    server_pid=
  fi
  if [[ -n "$monitor_pid" ]]; then
    kill "$monitor_pid" 2>/dev/null || true
    wait "$monitor_pid" || true
    monitor_pid=
  fi
}
trap stop EXIT
for arm in equal-kv-fp16 equal-kv-int8 equal-memory-int8 equal-memory-fp16; do
  exp_dir="$out/$arm"
  if [[ -f "$exp_dir/results.json" ]] && jq -e 'length == 6' "$exp_dir/results.json" >/dev/null; then
    continue
  fi
  if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    echo "Port $port is already serving" >&2
    exit 1
  fi
  mkdir -p "$exp_dir"
  bash "$src/run-server.sh" "$exp_dir" "${arm##*-}" "${arm%-*}" "$port" &
  server_pid=$!
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,clocks.current.sm \
    --format=csv,nounits -lms 500 > "$exp_dir/gpu.csv" &
  monitor_pid=$!
  for ((try=0; try<120; try++)); do
    if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
      break
    fi
    kill -0 "$server_pid"
    sleep 1
  done
  curl -fsS "http://127.0.0.1:$port/health" >/dev/null
  echo "Replay $arm"
  export PYTHONDONTWRITEBYTECODE=1
  uv run --no-project --python "$venv/bin/python" "$venv/bin/python" "$src/replay.py" \
    "$exp_dir" --port "$port" > "$exp_dir/replay.log" 2>&1
  stop
done
