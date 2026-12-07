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
kv_bytes=2189426688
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
printf '1\t1024\t512\n2\t512\t1024\n' > orders.tsv
nvidia-smi --query-compute-apps=pid,process_name,used_gpu_memory --format=csv > gpu-compute-start.csv
if [[ $(wc -l < gpu-compute-start.csv) -ne 1 ]]; then
    echo "GPU already has a compute process" >&2
    exit 1
fi

run_blocks() {
    local block first second budget dir attempt stamp capacity
    while IFS=$'\t' read -r block first second; do
        for budget in "$first" "$second"; do
            dir="$out/block-$block/$budget"
            [[ ! -f "$dir/complete" ]] || continue
            mkdir -p "$dir"
            if curl --noproxy '*' -sS --max-time 2 "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
                echo "Port $port is already in use" >&2
                exit 1
            fi
            stamp=$(date --iso-8601=seconds)
            echo "$stamp Starting block=$block budget=$budget"
            nvidia-smi --query-gpu=timestamp,name,driver_version,memory.total,memory.used,temperature.gpu,utilization.gpu,power.draw --format=csv > "$dir/gpu-start.csv"
            server_pid_file="$dir/server.pid"
            : > "$server_pid_file"
            (
                cd "$dir"
                export HEAD_EXPERIMENT_COUNTS="$dir/heads.bin" HEAD_EXPERIMENT_VARIANT=exact
                export VLLM_CACHE_ROOT="$out/cache/$budget/vllm"
                export TORCHINDUCTOR_CACHE_DIR="$out/cache/$budget/inductor"
                exec uv run --no-project --python "$venv/bin/python" bash -c '
                    pid_file=$1
                    shift
                    echo "$$" > "$pid_file"
                    exec "$@"
                ' bash "$server_pid_file" "$venv/bin/vllm" serve "$model" \
                    --served-model-name qwen3 --host 127.0.0.1 --port "$port" \
                    --max-model-len 2048 --max-num-seqs 12 --max-num-batched-tokens "$budget" \
                    --kv-cache-memory-bytes "$kv_bytes" --enable-chunked-prefill \
                    --gpu-memory-utilization 0.64 --no-enable-prefix-caching \
                    --attention-backend FLASH_ATTN --worker-cls serve_shared.SharedServingWorker \
                    > server.log 2>&1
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
            if [[ "$capacity" != "14,848" ]]; then
                echo "Expected 14,848 KV tokens, got ${capacity:-missing} in $dir/server.log" >&2
                exit 1
            fi
            grep -F "Chunked prefill is enabled with max_num_batched_tokens=$budget." "$dir/server.log"
            echo "${capacity//,/}" > "$dir/kv-tokens.txt"
            echo "KV capacity=$capacity"
            nvidia-smi --query-gpu=timestamp,memory.used,temperature.gpu,utilization.gpu,power.draw,clocks.current.sm \
                --format=csv -lms 1000 > "$dir/gpu-replay.csv" &
            monitor_pid=$!
            "${py[@]}" "$src/replay_budget.py" "$dir" "$block" "$budget" "$port" \
                2>&1 | tee "$dir/replay.log"
            stop
            touch "$dir/complete"
        done
    done < orders.tsv
}

run_blocks
