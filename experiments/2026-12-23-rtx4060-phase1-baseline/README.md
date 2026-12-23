# Qwen3-4B-AWQ · Phase 1 端到端基线

## 复现

从本归档目录运行。脚本使用预装的 vLLM 0.34.0 wheel 和本地模型快照，保留服务端与客户端的实际命令。可用 `VLLM_BENCH_ENV`、`VLLM_BENCH_MODEL`、`VLLM_BENCH_PORT` 覆盖默认路径及端口。

```bash
phase1_run=$(mktemp -d /tmp/qwen3-phase1.XXXXXX)
bash scripts/run-phase1.sh "$phase1_run/raw"
uv run --offline --no-project --python /root/.venvs/vllm/bin/python \
  /root/.venvs/vllm/bin/python scripts/summarize-phase1.py "$phase1_run/raw" \
  > "$phase1_run/summary.json"
```

硬件、模型设置与实际内核路径见 [environment.md](environment.md)。服务配置参照既有归档的原生 tied FP16 LM head，不加载实验 worker。与旧服务记录相比，本轮固定 9,728 KV token、上限 4,096、1024 token 的调度预算。原始记录按仓库约定归档到资料仓库 `experiments/2026-12-23-rtx4060-phase1-baseline/`。

## 工作负载与统计

- 数据为合成 token ID，区间为 1024–25103，固定模型分词映射。采样温度 0、top-p 1、忽略 EOS 并限制到表中输出长度。逐请求核对返回 token 数并保存输出 token 序列 SHA-256。
- 每种负载先用种子 1617 预热一组。闭环预热请求数等于并发上限，混合负载预热三条并发请求。测量以 617–619 为种子，每个点三轮，每轮 24 条请求，按轮打乱负载顺序。
- 闭环保持至多指定数量的在途请求。混合负载按固定种子的开环时序在 8 秒内提交 24 条请求，其中 16 条为短请求（64/32），8 条为长请求（1536/96），到达率为每秒 3 条。
- TTFT 从客户端发出请求至收到首个带输出 token 的 SSE 块。E2E 至最后一个带 token 的块。TPOT 对每请求以 `(E2E - TTFT) / (输出 token 数 - 1)` 计算。ITL 统计相邻可见输出块的间隔。TTFT、TPOT、E2E 和 ITL 的 P50/P95/P99 都从三轮样本合并计算，P99 尤其受每档 72 条请求的样本规模限制。
- 吞吐按从发出请求至最后输出的测量窗计算，开环分母至少为 8 秒。表中吞吐取三轮中位数。GPU 峰值为 200 ms 采样最大值，利用率为每轮平均值的中位数，均采用整卡口径。这些采样值不提供 SM 占用率、实际 DRAM 字节或 kernel 空闲比例。

## 实测结果

| 负载（输入/输出 token） | TTFT P95 ms | TPOT P95 ms | ITL P95 ms | E2E P95 ms | 输出 tok/s | 请求/s | GPU 峰值 MiB | GPU 平均利用率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Prefill 128/8 · C1 | 65.0 | 14.6 | 15.2 | 164.6 | 51.3 | 6.42 | 6,295 | 94.8% |
| Prefill 1024/8 · C1 | 390.2 | 15.8 | 16.2 | 500.4 | 17.1 | 2.13 | 6,362 | 97.5% |
| Prefill 3072/8 · C1 | 1190.5 | 15.9 | 17.1 | 1298.0 | 6.3 | 0.78 | 6,346 | 99.0% |
| Prefill 1024/8 · C4 | 1457.2 | 162.4 | 362.9 | 1926.9 | 20.4 | 2.54 | 6,299 | 99.3% |
| Decode 64/32 · C1 | 52.5 | 15.0 | 15.4 | 514.9 | 67.4 | 2.10 | 6,359 | 95.6% |
| Decode 64/128 · C1 | 56.3 | 14.3 | 15.2 | 1869.1 | 70.5 | 0.55 | 6,396 | 97.9% |
| Decode 64/128 · C4 | 129.4 | 16.4 | 16.8 | 2182.6 | 253.2 | 1.98 | 6,307 | 98.5% |
| Decode 64/128 · C8 | 211.6 | 15.5 | 16.0 | 2080.9 | 495.6 | 3.87 | 6,266 | 97.7% |
| 混合开环 · 3 请求/s | 1359.0 | 71.4 | 226.7 | 5093.8 | 121.0 | 2.27 | 6,259 | 94.0% |

全部分位数、逐轮统计、并发间输出序列校验和混合负载分层结果见 [summary.json](results/summary.json)。

## 观察与适用范围

- 固定并发 1 和 8 个输出 token 时，输入从 128 增至 3,072，TTFT P95 从 65.0 增至 1,190.5 ms，ITL P95 从 15.2 增至 17.1 ms。增加的时延主要落在首 token 之前。
- 64/128 的闭环解码从 C1 到 C8，输出吞吐从 70.5 增至 495.6 token/s（7.03 倍），TTFT P95 从 56.3 增至 211.6 ms，ITL P95 从 15.2 增至 16.0 ms。
- 混合负载吞吐中位数为 2.27 请求/秒，低于 3 请求/秒的供给速率，测量窗延长到 9.635–11.124 秒。总体 TTFT/ITL P95 为 1,359.0/226.7 ms，短请求 ITL P95 为 263.5 ms。三个混合试验的服务端平均排队时间分别为 150.2、84.8、1.6 ms，均未发生抢占。排队与输出间隔需用后续受控 trace 做归因。
- 648 个计时请求全部完成，输出 token 数全部精确符合设定，所有被计时的输出块各含一个 token。相同输入的完整输出序列在解码 C1/C4、C1/C8 间分别有 70/72、69/72 一致，1024/8 prefill C1/C4 为 71/72。这些差异出现在原生基线，原因未查明。后续验证优化时需要固定同一请求形状、并发与到达序列，并额外保留逐 token 或 logits 对照。

## 归档文件

[实际服务命令](raw/server-command.txt) · [实际客户端命令](raw/client-command.txt) · [逐请求数据](raw/trials.jsonl) · [服务日志](raw/server.log) · [GPU 遥测](raw/gpu-samples.csv) · [首次失败记录](first-attempt/client-error.txt) · [实验日志](experiment_log.md)

可直接用归档原始数据验证汇总，无需运行 GPU。

```bash
uv run --offline --no-project --python /root/.venvs/vllm/bin/python \
  /root/.venvs/vllm/bin/python scripts/summarize-phase1.py raw \
  > /tmp/qwen3-phase1-recomputed.json
cmp /tmp/qwen3-phase1-recomputed.json results/summary.json
```

代码提交：7a51bd31c29b6770204e4dc25f8914474846cbf6。使用归档 raw 数据重算汇总并核对 SHA-256，基线代码也通过了提交钩子。
