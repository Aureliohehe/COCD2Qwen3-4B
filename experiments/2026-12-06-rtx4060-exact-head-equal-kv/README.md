# RTX 4060 上无损输入共享 INT8 的同 KV 容量回放

2026 年 12 月 6 日在 RTX 4060 Laptop GPU 上比较独立 INT8 输出副本与无损输入共享 INT8。两个方案均使用 Qwen3-4B-AWQ 快照 `74d4bd2bd4bff9cafc9345221320bffb08b406a3`，已安装的 vLLM 报告版本 `0.34.0` 和提交标识 `g62d4bc3c7`。复用上一轮资料提交 `06ae269bee7476e551266f4d32942a74ecc27fa3` 的服务与回放脚本。 [GPU 启动状态](data/gpu.txt) · [vLLM 版本](data/vllm-version.txt)

两方案以 1,434,451,968 字节显式分配 KV Cache，启动日志确认各有 9,728 token。沿用 FlashAttention 2、最长上下文 2,048、最多 12 个并行序列、每步 1,024 token 预算和关闭前缀缓存的配置。每次服务启动后预热，再回放相同的三条 6 请求/秒序列。每条序列在 8 秒内送达 48 个请求，其中 16 个长请求、32 个短请求。第一组先启动独立副本，第二组先启动无损输入共享版。两组复用相同序列，因此六个配对观测来自三条不同序列和两种启动顺序。 [上一轮固定显存结果](../2026-12-03-rtx4060-shared-int8-head/README.md)

同容量下，无损输入共享版相对独立副本的长请求 P95 首 token 延迟变化为 −9.4% 至 +13.1%，六个配对差值的中位数为 +1.2%。输出吞吐的配对变化中位数为 −0.6%。两种启动顺序下，两个方案在序列 1、2、3 上各有 0、0、3 次抢占，短请求达标吞吐均为零。固定显存实验中的稳定延迟收益在同容量条件下未复现，结果支持 KV 容量是重要因素。固定显存和同容量实验分日执行，容量贡献的精确比例仍待测量。 [逐轮汇总](data/summary.json)

## 复现

从资料仓库根目录执行。可用 `VLLM_BENCH_ENV` 和 `VLLM_BENCH_MODEL` 指定虚拟环境与本地快照。回放依次独占 GPU 服务，使用本机 8127 端口。汇总核对四次启动的实际 KV 容量、逐轮 INT8 分派比例以及与上次归档一致的逐请求到达时间和输入输出长度。

```bash
exp=experiments/2026-12-06-rtx4060-exact-head-equal-kv
ref=experiments/2026-12-03-rtx4060-shared-int8-head/data/exact-online/separate/results.json.gz
out=$(mktemp -d /tmp/qwen3-equal-kv.XXXXXX)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
bash "$exp/run.sh" "$out"
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
  "$exp/summarize.py" "$out" "$ref" > "$out/summary.json"
```

`data/pair-1/` 与 `data/pair-2/` 分别保留两个启动顺序下的服务日志、回放日志和逐请求记录。 [配对汇总](data/summary.json)
