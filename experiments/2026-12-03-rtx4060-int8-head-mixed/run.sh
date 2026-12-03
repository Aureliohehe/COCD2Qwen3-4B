#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
out=$1
port=${2:-8127}
mkdir -p "$out"
out=$(realpath "$out")
head8="$src/../2026-12-03-rtx4060-int8-head-serving"
head12="$src/../2026-12-03-rtx4060-int8-head-rows12"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$head12:$head8${PYTHONPATH:+:$PYTHONPATH}"
export HEAD_VLLM_CACHE_ROOT="$out/cache/vllm"
export HEAD_INDUCTOR_CACHE_DIR="$out/cache/inductor"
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

run_phase() {
  local mode=$1 tag=$2 expected=$3
  shift 3
  local run_dir="$out/mixed-$mode-$tag"
  if [[ -f "$run_dir/results.json.gz" ]] &&
    gzip -dc "$run_dir/results.json.gz" | jq -e "length == $expected" >/dev/null; then
    return
  fi
  if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
    echo "Port $port is already serving" >&2
    exit 1
  fi
  mkdir -p "$run_dir"
  if [[ "$mode" == fp16 ]]; then
    bash "$head8/run-server.sh" "$run_dir" fp16 equal-memory "$port" &
  else
    bash "$head12/serve.sh" "$run_dir" "$port" &
  fi
  server_pid=$!
  nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,clocks.current.sm \
    --format=csv,nounits -lms 500 > "$run_dir/gpu.csv" &
  monitor_pid=$!
  for ((attempt=0; attempt<120; attempt++)); do
    if curl -fsS "http://127.0.0.1:$port/health" >/dev/null 2>&1; then break; fi
    kill -0 "$server_pid"
    sleep 1
  done
  curl -fsS "http://127.0.0.1:$port/health" >/dev/null
  echo "Replay $mode rounds $*"
  uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
    "$src/replay_mixed.py" "$run_dir" "$mode" "$@" --port "$port" > "$run_dir/replay.log" 2>&1
  stop
}

run_phase fp16 r1 4 1
run_phase int8 r12 14 1 2
run_phase fp16 r23 6 2 3
run_phase int8 r3 6 3
