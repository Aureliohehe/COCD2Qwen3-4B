#!/usr/bin/env bash
set -euo pipefail

script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
research_dir=$(dirname "$script_dir")
run_dir=$(realpath -m "${1:?usage: run-phase1.sh NEW_OUTPUT_DIRECTORY}")
model=${VLLM_BENCH_MODEL:-"$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3"}
venv=${VLLM_BENCH_ENV:-"$HOME/.venvs/vllm"}
port=${VLLM_BENCH_PORT:-8127}
base_url="http://127.0.0.1:$port"
mode=${2:-phase1}
mkdir "$run_dir"
cd "$run_dir"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
unset PYTHONPATH
py=(uv run --offline --no-project --python "$venv/bin/python" "$venv/bin/python")
[[ -f "$model/config.json" ]]
if curl --noproxy '*' -fsS --max-time 1 "$base_url/health" >/dev/null 2>&1; then
    echo "An existing server owns $base_url" >&2
    exit 1
fi
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader > gpu-compute-before.csv
if [[ -s gpu-compute-before.csv ]]; then
    echo "GPU already has a visible compute process" >&2
    exit 1
fi
"${py[@]}" - <<'PY' > environment.json
import importlib.metadata as metadata
import json
import platform
import torch
import triton
import vllm

device = torch.cuda.get_device_properties(0)
print(json.dumps({
    "os": platform.platform(),
    "python": platform.python_version(),
    "vllm_distribution": metadata.version("vllm"),
    "vllm_version": vllm.__version__,
    "vllm_import": vllm.__file__,
    "torch": torch.__version__,
    "torch_cuda": torch.version.cuda,
    "triton": triton.__version__,
    "gpu": device.name,
    "capability": [device.major, device.minor],
    "total_memory_bytes": device.total_memory,
    "sm_count": device.multi_processor_count,
    "l2_bytes": device.L2_cache_size,
}, indent=2))
PY
cp "$model/config.json" model-config.json
cp "$model/generation_config.json" generation-config.json
nvidia-smi > gpu-before.txt
lscpu > cpu.txt
free -b > memory.txt
cp /etc/os-release os-release.txt
date -Iseconds > start-time.txt

serve=("${py[@]}" -m vllm.entrypoints.cli.main serve "$model" --host 127.0.0.1 --port "$port"
    --served-model-name qwen3 --dtype half --seed 617 --generation-config vllm
    --max-model-len 4096 --max-num-seqs 12 --max-num-batched-tokens 1024
    --enable-chunked-prefill --no-enable-prefix-caching --gpu-memory-utilization 0.65
    --kv-cache-memory-bytes 1434451968)
client=("${py[@]}" "$research_dir/benchmarks/phase1.py" "$base_url" "$run_dir")
case "$mode" in
    phase1) ;;
    pairs|profile|budget|threshold|cadence|mixed-cap|confirm-base|confirm-mixed-cap)
        serve+=(--enable-per-request-metrics)
        client=("${py[@]}" "$research_dir/benchmarks/phase2.py" "$base_url" "$run_dir" "$mode" "${3:-1}")
        ;;
    *) echo "Unknown benchmark mode: $mode" >&2; exit 2 ;;
esac
if [[ "$mode" == profile ]]; then
    serve+=(--profiler-config '{"profiler":"torch","torch_profiler_dir":"traces","torch_profiler_with_stack":false,"ignore_frontend":true,"detailed_trace_annotation":true}')
elif [[ "$mode" == budget ]]; then
    serve+=(--max-num-batched-tokens 512)
elif [[ "$mode" == threshold ]]; then
    serve+=(--long-prefill-token-threshold 512)
elif [[ "$mode" == cadence ]]; then
    serve+=(--prefill-schedule-interval 2)
elif [[ "$mode" == mixed-cap || "$mode" == confirm-mixed-cap ]]; then
    export PYTHONPATH="$research_dir/benchmarks"
    serve+=(--async-scheduling --scheduler-cls mixed_budget.MixedBudgetScheduler)
fi
printf '%q ' "${serve[@]}" > server-command.txt
printf '\n' >> server-command.txt
printf '%q ' "${client[@]}" > client-command.txt
printf '\n' >> client-command.txt
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu,temperature.gpu,clocks.sm,power.draw \
    --format=csv,nounits -lms 200 > gpu-samples.csv &
monitor_pid=$!
"${serve[@]}" > server.log 2>&1 &
server_pid=$!
# shellcheck disable=SC2329 # Called by the EXIT trap.
cleanup() {
    kill "$server_pid" "$monitor_pid" 2>/dev/null || true
    wait "$server_pid" "$monitor_pid" 2>/dev/null || true
}
trap cleanup EXIT
for ((attempt=0; attempt<300; attempt++)); do
    if curl --noproxy '*' -fsS --max-time 1 "$base_url/health" >/dev/null 2>&1; then
        curl --noproxy '*' -fsS "$base_url/metrics" > metrics-before.txt
        "${client[@]}" 2>&1 | tee client.log
        curl --noproxy '*' -fsS "$base_url/metrics" > metrics-after.txt
        nvidia-smi > gpu-after.txt
        exit 0
    fi
    if ! kill -0 "$server_pid" 2>/dev/null; then
        tail -50 server.log >&2
        exit 1
    fi
    sleep 1
done
echo "Server did not become ready" >&2
exit 1
