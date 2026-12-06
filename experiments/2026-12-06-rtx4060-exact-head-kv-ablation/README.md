# RTX 4060 上无损输入共享 INT8 的 KV 容量消融

本实验在同一台 RTX 4060 Laptop GPU 上显式分配 KV Cache，复用 Qwen3-4B-AWQ 快照 `74d4bd2bd4bff9cafc9345221320bffb08b406a3` 及上一轮的服务与回放代码，资料基准提交为 `e9d5d750b3f1e0e824099b669fab55d7711f755a`。 [同容量回放](../2026-12-06-rtx4060-exact-head-equal-kv/README.md) · [vLLM 版本](data/vllm-version.txt)

| 配置 | 输入与输出词表 | KV 分配字节 | 实际 KV token |
| --- | --- | ---: | ---: |
| `separate-low` | 独立 FP16 输入与 INT8 输出副本 | 1,434,451,968 | 9,728 |
| `exact-low` | 无损 FP16 输入恢复与共享 INT8 输出 | 1,434,451,968 | 9,728 |
| `exact-high` | 无损 FP16 输入恢复与共享 INT8 输出 | 2,189,426,688 | 14,848 |

三个配置轮换启动顺序，每个配置分别处于首位、中间和末位一次。每次重新启动服务并预热，依次回放同三条 6 请求/秒的八秒序列，每条有 16 个长请求和 32 个短请求。固定 FlashAttention 2、最长上下文 2,048、最多 12 个并发序列、每步 1,024 token 的调度预算，并关闭前缀缓存。共有九个配对观测，来自三条不同的到达序列和三种启动顺序。 [启动顺序](data/orders.tsv)

| 配对比较 | 长请求 P95 TTFT 变化中位数 | 输出吞吐变化中位数 |
| --- | ---: | ---: |
| 无损共享版从 9,728 扩到 14,848 token | −1.76 s（−22.0%） | +8.9% |
| 同为 9,728 token，从独立副本换成无损共享版 | −0.12 s（−1.4%） | +0.7% |
| 从低容量独立副本换成高容量无损共享版 | −1.88 s（−23.2%） | +11.1% |

只扩 KV 容量时，九个配对观测的长请求 P95 TTFT 均下降，幅度为 13.4%–29.4%。容量相同的实现对照中，长请求 P95 TTFT 变化范围为 −10.9% 至 +14.3%。每组的第三条序列在两种低容量配置中均发生 3 次抢占，高容量配置各轮均为零。三种配置的短请求达标吞吐均为零。这些结果支持 KV 容量是所测混合负载下长请求延迟收益的主要来源。配对结果覆盖同一台设备和三条重复使用的到达序列。 [逐轮指标](data/summary.json)

## 复现

从资料仓库根目录执行。可用 `VLLM_BENCH_ENV` 和 `VLLM_BENCH_MODEL` 指定已有虚拟环境与本地模型快照。服务使用环回地址和 8127 端口，九次启动依次运行。汇总会校验实际 KV 容量、实际 INT8 分派率和与参考归档相同的逐请求到达时间及输入输出长度。

```bash
exp=experiments/2026-12-06-rtx4060-exact-head-kv-ablation
ref=experiments/2026-12-03-rtx4060-shared-int8-head/data/exact-online/separate/results.json.gz
out=$(mktemp -d /tmp/qwen3-kv-ablation.XXXXXX)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
bash "$exp/run.sh" "$out"
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
  "$exp/summarize.py" "$out" "$ref" > "$out/summary.json"
```

每组的目录保留 GPU 启动状态、服务日志、回放日志和压缩的逐请求记录。 [逐轮汇总](data/summary.json)
