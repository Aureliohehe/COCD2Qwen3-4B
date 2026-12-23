# RTX 4060 · 混合推理的 prefill/decode 干扰

## 对照与结果

2026-12-23，沿用 Phase 1 的 vLLM wheel、模型快照、Marlin、FlashAttention 2、CUDA Graph 和 9,728 KV token。在 8 秒开环窗口内以 3 请求/秒回放。六个种子各做一次配对并交替先后顺序。短请求固定为 64 输入、32 输出 token；8 条伴随请求固定到达时间和 96 输出 token，只改前缀长度（1,536 对 64，短版保留长版前 64 个 token）。288 个正式计时请求均返回预定长度。正式计时未开启 profiler。

| 条件 | 短请求 ITL P95 逐轮取值 | 短请求排队 P95 逐轮取值 |
| --- | --- | --- |
| 64 token 伴随输入 | 19.3–33.3 ms | 0.01–0.02 ms |
| 1,536 token 伴随输入 | 206.5–320.1 ms | 10.2–1,648.3 ms |

长伴随输入下，短请求 ITL P95 的配对中位增幅为 915.6%，6/6 对均增加。短请求 TTFT P95 的配对中位差为 +1,187.6 ms，两条件下客户端发出延迟 P95 均低于 2.3 ms。长输入组在种子 622 有一次抢占，其余轮次没有抢占。短请求输出序列有 92/96 一致，原始 token 与首次差异位置保留在归档中。对照改变了同批请求的 shape，Phase 1 原生基线跨并发也观察到少量差异。

## 独立的 CUDA 时间线

选取种子 617 和 618，每条件捕获最早九条请求，Kineto 限制 144 步。以同线程 CUDA runtime correlation 关联 CPU worker 步标注和 GPU kernel。GPU 时间统计使用核执行区间并集。对齐采用 trace 的基准时间和同机客户端 epoch，统计限定在 GPU 捕获窗口完整覆盖的输出间隔。profile 开销影响运行次序，正式性能采用上面的无 profiler 数据。

| Trace | 同步出现 prefill 与 decode 的步内 GPU 忙时 P50 | 纯 decode 步内 GPU 忙时 P50 | 短请求 ≥50 ms 的输出间隔与混合步 GPU 执行重合 |
| --- | ---: | ---: | ---: |
| 长伴随 617 | 234.4 ms | 14.5 ms | 12/12 |
| 长伴随 618 | 144.2 ms | 13.5 ms | 10/10 |
| 短伴随 617 | 41.4 ms | 11.9 ms | 2/2 |
| 短伴随 618 | 35.3 ms | 11.7 ms | 0/0 |

两条长伴随 trace 的 ≥50 ms 短请求间隔中，混合步 GPU kernel 的累计重合时间占这些间隔总时长的 95.0% 和 94.7%。这表明 GPU 上的混合执行贡献了这批长输出间隔，同时首 token 前仍有额外排队。重合统计为时间关联，未逐请求重建 worker 的每个 decode token。GPU 全窗忙时、CUDA launch API 分位数、同步调用计数与按 kernel 名称归类的 Marlin/Attention 等时间见 JSON。未采集 DRAM 计数器，也没有把 CUDA API 时间解释为独立 CPU–GPU 同步代价。

## 源码与已有机制

| 链路 | 源码位置 |
| --- | --- |
| 输入 token budget、长 prefill 阈值、等待队列 | [Scheduler.schedule](https://github.com/vllm-project/vllm/blob/c98998bb4eaf8f9f6f5f056b9c5a2effe5a3eef2/vllm/v1/core/sched/scheduler.py#L735) |
| GPU 执行、CUDA Graph | [GPU ModelRunner.execute_model](https://github.com/vllm-project/vllm/blob/c98998bb4eaf8f9f6f5f056b9c5a2effe5a3eef2/vllm/v1/worker/gpu/model_runner.py#L1865) |
| 量化投影分派 | [AutoAWQMarlinLinearMethod](https://github.com/vllm-project/vllm/blob/c98998bb4eaf8f9f6f5f056b9c5a2effe5a3eef2/vllm/model_executor/layers/quantization/auto_awq.py#L392) |
| Attention 与 KV | [FlashAttentionImpl](https://github.com/vllm-project/vllm/blob/c98998bb4eaf8f9f6f5f056b9c5a2effe5a3eef2/vllm/v1/attention/backends/flash_attn.py#L1154) |

vLLM 已有长 prefill cap、自适应阈值和单 rank prefill cadence。当前验证优先使用运行 wheel 自带的能力。全局预算和单请求 cap 分开比较，避免把配置变化当成新调度机制。[vLLM #58459](https://github.com/vllm-project/vllm/pull/58459)

[配对汇总](results/phase2-pairs.json) · [Trace 汇总](results/phase2-profile.json)
