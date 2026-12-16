#!/usr/bin/env bash
set -euo pipefail
src=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
step=${1:-summary}
out=${2:-$(mktemp -d /tmp/qwen3-lm-head-report.XXXXXX)}
mkdir -p "$out"
out=$(realpath "$out")
base="$src/2026-12-02-rtx4060-qwen3-4b-awq"
head="$src/2026-12-03-rtx4060-lm-head-int8"
threshold="$src/2026-12-03-rtx4060-int8-head-rows12"
mixed="$src/2026-12-03-rtx4060-int8-head-mixed"
kv="$src/2026-12-03-rtx4060-lm-head-kv-ablation"
shared="$src/2026-12-03-rtx4060-shared-int8-head"
equal_kv="$src/2026-12-06-rtx4060-exact-head-equal-kv"
exact_kv="$src/2026-12-06-rtx4060-exact-head-kv-ablation"
goodput="$src/2026-12-07-rtx4060-mixed-slo-goodput"
prefill="$src/2026-12-07-rtx4060-chunked-prefill-budget"
final_fp16="$src/2026-12-16-rtx4060-exact-shared-fp16-b512"
py=(uv run --no-project --python "$venv/bin/python" "$venv/bin/python")
export PYTHONDONTWRITEBYTECODE=1

verify_results() {
  local archived=$1 generated=$2 file
  for file in "$archived"/*.csv "$archived"/*.json; do
    cmp "$file" "$generated/${file##*/}"
  done
}

case "$step" in
  summary|verify-summary)
    if [[ -z "${VLLM_BENCH_ENV:-}" ]]; then
      py=(uv run --no-project --python 3.12 python)
    fi
    TZ=Asia/Shanghai "${py[@]}" "$base/summarize.py" > "$out/baseline.txt"
    "${py[@]}" "$head/summarize.py" "$head"/model/pair* > "$out/model.json"
    mkdir -p "$out/threshold" "$out/mixed"
    cp "$threshold/data/results.json" "$out/threshold/"
    "${py[@]}" "$threshold/summarize.py" "$out/threshold"
    for source in "$mixed"/data/mixed-*; do
      label=${source##*/}
      ln -sfnT "$source" "$out/mixed/$label"
    done
    "${py[@]}" "$mixed/summarize.py" "$out/mixed"
    "${py[@]}" "$kv/summarize.py" "$kv/data" > "$out/kv-ablation.csv"
    "${py[@]}" "$shared/summarize.py" "$shared/data" > "$out/shared.json"
    "${py[@]}" "$shared/summarize.py" "$shared/data/exact-online" --serving-only \
      > "$out/exact-online.json"
    "${py[@]}" "$equal_kv/summarize.py" "$equal_kv/data" "$shared/data/exact-online/separate/results.json.gz" > "$out/exact-equal-kv.json"
    "${py[@]}" "$exact_kv/summarize.py" "$exact_kv/data" "$shared/data/exact-online/separate/results.json.gz" > "$out/exact-kv-ablation.json"
    "${py[@]}" "$goodput/summarize.py" "$goodput/data" "$out/mixed-slo-goodput"
    "${py[@]}" "$prefill/summarize.py" "$prefill/data" "$out/chunked-prefill-budget"
    "${py[@]}" "$final_fp16/summarize.py" "$final_fp16/data" "$out/final-fp16"
    if [[ "$step" == verify-summary ]]; then
      verify_results "$goodput/results" "$out/mixed-slo-goodput"
      verify_results "$prefill/results" "$out/chunked-prefill-budget"
      verify_results "$final_fp16/results" "$out/final-fp16"
      echo "Verified archived CSV and JSON results for all three serving comparisons."
    fi
    ;;
  kernel)
    if [[ -z "${CUPTI_BINDINGS:-}" ]]; then
      export CUPTI_BINDINGS="$out/cupti-bindings"
      uv pip install --python "$venv/bin/python" --target "$CUPTI_BINDINGS" \
        --no-deps cupti-python==13.2.0
    fi
    bash "$head/run.sh" "$out"
    ;;
  model)
    bash "$head/prepare-arc.sh" "$out"
    bash "$head/run-model.sh" "$out/model/pair1-int8" int8 --arc "$out/arc-sample.json"
    bash "$head/run-model.sh" "$out/model/pair1-fp16" fp16 --arc "$out/arc-sample.json"
    bash "$head/run-model.sh" "$out/model/pair2-fp16" fp16 --arc "$out/arc-sample.json" --seed 1
    bash "$head/run-model.sh" "$out/model/pair2-int8" int8 --arc "$out/arc-sample.json" --seed 1
    "${py[@]}" "$head/summarize.py" "$out"/model/pair* > "$out/model/summary.json"
    ;;
  threshold)
    if curl -fsS http://127.0.0.1:8127/health >/dev/null 2>&1; then
      echo "Port 8127 is already serving" >&2
      exit 1
    fi
    bash "$threshold/serve.sh" "$out" &
    server_pid=$!
    trap 'kill "$server_pid" 2>/dev/null || true; wait "$server_pid" || true' EXIT
    bash "$threshold/replay-pairs.sh" "$out"
    "${py[@]}" "$threshold/summarize.py" "$out"
    ;;
  mixed)
    bash "$mixed/run.sh" "$out"
    "${py[@]}" "$mixed/summarize.py" "$out"
    ;;
  kv)
    bash "$kv/run.sh" "$out"
    "${py[@]}" "$kv/summarize.py" "$out" > "$out/kv-ablation.csv"
    ;;
  shared)
    bash "$head/prepare-arc.sh" "$out"
    for mode in shared fp16 separate exact; do
      bash "$shared/run-model.sh" "$out/model/$mode" "$mode" "$out/arc-sample.json"
    done
    bash "$shared/run-serving.sh" "$out/serving"
    "${py[@]}" "$shared/summarize.py" "$out" > "$out/summary.json"
    ;;
  final-fp16)
    bash "$final_fp16/run.sh" "$out/data"
    "${py[@]}" "$final_fp16/summarize.py" "$out/data" "$out/results"
    ;;
  *)
    echo "Usage: $0 {summary|verify-summary|kernel|model|threshold|mixed|kv|shared|final-fp16} [output-directory]" >&2
    exit 2
    ;;
esac
printf '%s\n' "$out"
