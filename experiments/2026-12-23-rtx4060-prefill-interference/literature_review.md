# Phase 1 背景与已有实现

- AWQ 说明了 activation-aware W4 权重量化与硬件友好的分组布局。当前模型已有 AWQ，基线将整个 checkpoint 与实际后端固定。[AWQ](https://arxiv.org/abs/2306.00978)
- Marlin 的权重打包、分块和流水已经用于低比特 GEMM。单卡端到端基线不能从论文给出的独立算子收益外推。[MARLIN](https://arxiv.org/abs/2408.11743)
- PagedAttention 减少 KV 分配碎片。vLLM 已支持连续批处理和 chunked prefill，下一阶段应定位当前实现的调度边界。[PagedAttention](https://arxiv.org/abs/2309.06180) · [Sarathi-Serve](https://arxiv.org/abs/2403.02310)
- TTFT、TPOT 和 ITL 按客户端的可观察事件区分。vLLM 文档也区分逐请求 TPOT 和流式块之间的 ITL。[vLLM 0.34.0 Benchmark CLI](https://docs.vllm.ai/en/v0.34.0/benchmarking/cli/)

GitHub 初查使用 `gh search prs 'chunked prefill mixed' --repo vllm-project/vllm` 和 `gh search issues 'AWQ Marlin performance' --repo vllm-project/vllm`。前者返回了 Triton prefill launch 重排和 PCP speculative 工作，后者在该查询下未返回结果。检索只建立背景，形成具体 patch 后才有足够范围做重复性判断。[vLLM #54344](https://github.com/vllm-project/vllm/pull/54344) · [vLLM #72272](https://github.com/vllm-project/vllm/pull/72272)
