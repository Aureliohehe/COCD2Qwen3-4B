#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
out=$1
mkdir -p "$out"
out=$(realpath "$out")
serving="$src/../2026-12-03-rtx4060-int8-head-serving"
rows12="$src/../2026-12-03-rtx4060-int8-head-rows12"
mixed="$src/../2026-12-03-rtx4060-int8-head-mixed"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$mixed:$rows12:$serving${PYTHONPATH:+:$PYTHONPATH}"
export HEAD_VLLM_CACHE_ROOT="$out/cache/vllm" HEAD_INDUCTOR_CACHE_DIR="$out/cache/inductor"
export HEAD_KV_CACHE_BYTES=1736441856
server_pid=
stop() {
  if [[ -n "$server_pid" ]]; then
    kill "$server_pid" 2>/dev/null || true
    wait "$server_pid" || true
    server_pid=
  fi
}
trap stop EXIT
for arm in int8-limited fp16-limited fp16-full; do
  dir="$out/$arm"
  if [[ -f "$dir/results.json.gz" ]] &&
      gzip -dc "$dir/results.json.gz" | jq -e 'length == 3' >/dev/null; then
    continue
  fi
  if curl -fsS http://127.0.0.1:8127/health >/dev/null 2>&1; then
    echo "Port 8127 is already serving" >&2
    exit 1
  fi
  mode=fp16
  case "$arm" in
    fp16-full)
      HEAD_KV_CACHE_BYTES=2189426688 bash "$serving/run-server.sh" "$dir" fp16 equal-kv & ;;
    fp16-limited) bash "$serving/run-server.sh" "$dir" fp16 equal-kv & ;;
    int8-limited) mode=int8-12; bash "$rows12/serve.sh" "$dir" & ;;
  esac
  server_pid=$!
  for ((attempt=0; attempt<120; attempt++)); do
    if curl -fsS http://127.0.0.1:8127/health >/dev/null 2>&1; then break; fi
    kill -0 "$server_pid"
    sleep 1
  done
  curl -fsS http://127.0.0.1:8127/health >/dev/null
  echo "Replay $arm"
  uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
    "$src/replay_matched.py" "$dir" "$mode" > "$dir/replay.log" 2>&1
  stop
done
