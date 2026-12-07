#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
experiments=${QWEN3_EXPERIMENTS_DIR:-$(cd -- "$src/.." && pwd)}
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
out=$(realpath -m "$1")
mkdir -p "$out"
shared="$experiments/2026-12-03-rtx4060-shared-int8-head"
threshold="$experiments/2026-12-03-rtx4060-int8-head-rows12"
head8="$experiments/2026-12-03-rtx4060-int8-head-serving"
port=${QWEN3_SCAN_PORT:-8127}
export PYTHONPATH="$shared:$threshold:$head8:$experiments/2026-12-03-rtx4060-lm-head-int8:$experiments/2026-12-03-rtx4060-int8-head-mixed"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 UV_CACHE_DIR="$out/cache/uv"
unset HEAD_KV_CACHE_BYTES
py=(uv run --no-project --python "$venv/bin/python" "$venv/bin/python")
server_pid=
server_pid_file=
monitor_pid=
stop() {
    if [[ -n "$server_pid" ]]; then
        local target attempt
        target=$server_pid
        if [[ -s "$server_pid_file" ]]; then
            read -r target < "$server_pid_file"
        fi
        kill -TERM "$target" 2>/dev/null || true
        for ((attempt=0; attempt<20; attempt++)); do
            kill -0 "$server_pid" 2>/dev/null || break
            sleep 1
        done
        if kill -0 "$server_pid" 2>/dev/null; then
            kill -KILL "$target" "$server_pid" 2>/dev/null || true
        fi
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
trap 'echo "Run failed at line $LINENO (status $?)" >&2' ERR
trap 'exit 130' INT
trap 'exit 143' TERM
cd "$out"
"${py[@]}" -P -c 'from vllm._version import __version__, __commit_id__; print(__version__, __commit_id__)' > version.txt
git -C "$experiments" rev-parse HEAD > experiment-source.txt
printf '%s\n' "$model" > model.txt

run_phase() {
    local phase=$1 offset=$2 group first second third arm dir attempt stamp worker capacity
    shift 2
    while read -r group first second third; do
        for arm in "$first" "$second" "$third"; do
            dir="$out/$phase/group-$group/$arm"
            [[ ! -f "$dir/complete" ]] || continue
            mkdir -p "$dir"
            if curl --noproxy '*' -sS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
                echo "Port $port is already in use" >&2
                exit 1
            fi
            case "$arm" in
                fp16) worker=online_worker.HeadExperimentWorker ;;
                separate) worker=threshold_worker.ThresholdWorker ;;
                exact) worker=serve_shared.SharedServingWorker ;;
            esac
            stamp=$(date --iso-8601=seconds)
            echo "$stamp Starting $phase group=$group arm=$arm"
            nvidia-smi --query-gpu=timestamp,name,driver_version,memory.total,memory.used,temperature.gpu,utilization.gpu,power.draw --format=csv > "$dir/gpu-start.csv"
            server_pid_file="$dir/server.pid"
            : > "$server_pid_file"
            (
                cd "$dir"
                export HEAD_EXPERIMENT_COUNTS="$dir/heads.bin" HEAD_EXPERIMENT_MODE=fp16
                export HEAD_EXPERIMENT_GATE="$dir/gate.bin" HEAD_EXPERIMENT_VARIANT=exact
                export VLLM_CACHE_ROOT="$out/cache/$arm/vllm"
                export TORCHINDUCTOR_CACHE_DIR="$out/cache/$arm/inductor"
                exec uv run --no-project --python "$venv/bin/python" bash -c '
                    pid_file=$1
                    shift
                    echo "$$" > "$pid_file"
                    exec "$@"
                ' bash "$server_pid_file" "$venv/bin/vllm" serve "$model" \
                    --served-model-name qwen3 --host 127.0.0.1 --port "$port" \
                    --max-model-len 2048 --max-num-seqs 12 --max-num-batched-tokens 1024 \
                    --gpu-memory-utilization 0.64 --no-enable-prefix-caching \
                    --attention-backend FLASH_ATTN --worker-cls "$worker" > server.log 2>&1
            ) &
            server_pid=$!
            for ((attempt=0; attempt<300; attempt++)); do
                if curl --noproxy '*' -fsS --max-time 4 "http://127.0.0.1:$port/health" >/dev/null 2>&1 && \
                    grep -q 'Application startup complete' "$dir/server.log"; then
                    break
                fi
                if ! kill -0 "$server_pid" 2>/dev/null; then
                    tail -60 "$dir/server.log" >&2
                    exit 1
                fi
                sleep 1
            done
            if (( attempt == 300 )); then
                echo "Service readiness timed out for $dir" >&2
                exit 1
            fi
            capacity=$(sed -nE 's/.*GPU KV cache size: ([0-9,]+) tokens.*/\1/p' "$dir/server.log" | tail -1)
            if [[ -z "$capacity" ]]; then
                echo "Could not read KV capacity from $dir/server.log" >&2
                exit 1
            fi
            echo "${capacity//,/}" > "$dir/kv-tokens.txt"
            echo "KV capacity=$capacity"
            nvidia-smi --query-gpu=timestamp,memory.used,temperature.gpu,utilization.gpu,power.draw,clocks.current.sm \
                --format=csv -lms 1000 > "$dir/gpu-replay.csv" &
            monitor_pid=$!
            "${py[@]}" "$src/replay_scan.py" "$dir" "$phase" "$arm" "$group" "$((offset+group))" "$port" "$@" 2>&1 | tee "$dir/replay.log"
            stop
            touch "$dir/complete"
        done
    done
}

run_phase discovery 100 1.5 3 4.5 6 <<'ORDERS'
1 fp16 separate exact
2 separate exact fp16
3 exact fp16 separate
ORDERS
read -r low high < <("${py[@]}" "$src/select_rates.py" "$out")
printf '%s %s\n' "$low" "$high" > confirmation-rates.txt
run_phase confirmation 200 "$low" "$high" <<'ORDERS'
1 exact separate fp16
2 fp16 exact separate
3 separate fp16 exact
ORDERS
