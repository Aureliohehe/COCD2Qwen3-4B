# Qwen3-4B 实验运行命令

命令在包含这两个子目录的父目录执行。当前默认环境为本地 vLLM wheel 与固定 Qwen3-4B-AWQ 快照。可覆盖 `VLLM_BENCH_ENV`、`VLLM_BENCH_MODEL` 与 `VLLM_BENCH_PORT`。运行器将生成实际服务配置与逐轮客户端数据。

```bash
phase_out=$(mktemp -d /tmp/qwen3-prefill-interference.XXXXXX)
for mode in pairs profile budget threshold cadence mixed-cap; do
  bash scripts/run-phase1.sh "$phase_out/$mode" "$mode"
done

bash scripts/run-phase1.sh "$phase_out/confirm-base-1" confirm-base 1
bash scripts/run-phase1.sh "$phase_out/confirm-mixed-cap-1" confirm-mixed-cap 1
bash scripts/run-phase1.sh "$phase_out/confirm-mixed-cap-2" confirm-mixed-cap 2
bash scripts/run-phase1.sh "$phase_out/confirm-base-2" confirm-base 2
```

测量与 trace 分别启动。profile 模式只剖析两个种子的两个条件，每条件取前九条请求。候选测量只改变被选配置或 scheduler 类。确认轮将两组启动顺序互换，每组跑三个新种子的主负载以及 1.5、4 请求/秒和纯 prefill、纯 decode 各一个诊断负载。

在有原始数据的目录中可重算 JSON。把下列命令中的 `$phase_out` 指向测量目录或归档的 `raw/`。

```bash
venv=${VLLM_BENCH_ENV:-"$HOME/.venvs/vllm"}
py=(uv run --offline --no-project --python "$venv/bin/python" "$venv/bin/python")
"${py[@]}" scripts/summarize-phase2.py pairs "$phase_out/pairs"
"${py[@]}" scripts/summarize-phase2.py profile "$phase_out/profile"
"${py[@]}" scripts/summarize-phase2.py candidate \
  "$phase_out/pairs" "$phase_out/mixed-cap"
"${py[@]}" scripts/summarize-phase2.py confirm \
  "$phase_out/confirm-base-1" "$phase_out/confirm-mixed-cap-1" \
  "$phase_out/confirm-base-2" "$phase_out/confirm-mixed-cap-2"
```
