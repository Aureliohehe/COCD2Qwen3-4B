# Qwen3-4B 课程项目资料

这里归档课程项目的文档、参考资料、演示文稿、讨论记录、数据来源和实验日志。

## 校验归档结果

在 Linux 上安装 `uv` 后，从仓库根目录运行以下命令。汇总校验使用 Python 3.12 标准库，无需 GPU、模型权重或 vLLM 安装。若本机缺少 Python 3.12，`uv` 会自动安装。

```bash
bash experiments/reproduce-lm-head.sh verify-summary
```

脚本重算汇总，并逐文件比较混合流量 SLO 扫描、分块 prefill 预算对照和最终 FP16 对照的归档 CSV 与 JSON。遇到缺失或不一致的文件时，脚本会报出文件路径并以非零状态退出。如需使用已有的虚拟环境，可将 `VLLM_BENCH_ENV` 指向该环境。

## 实验记录

- [2026-12-23 · RTX 4060 上 Qwen3-4B-AWQ 混合推理的 prefill 干扰](experiments/2026-12-23-rtx4060-prefill-interference/README.md)

- [2026-12-23 · RTX 4060 上 Qwen3-4B-AWQ 的 Phase 1 端到端基线](experiments/2026-12-23-rtx4060-phase1-baseline/README.md)

- [2026-12-02 · RTX 4060 上的 Qwen3-4B-AWQ 推理基线与 CUDA profiling](experiments/2026-12-02-rtx4060-qwen3-4b-awq/README.md)
- [2026-12-02 · RTX 4060 上的 FlashAttention 2 decode 上下文长度扫描](experiments/2026-12-02-rtx4060-attention-decode/README.md)
- [2026-12-02 · RTX 4060 上 FlashAttention 2 与 Triton Attention 的配对 A/B](experiments/2026-12-02-rtx4060-attention-backend-ab/README.md)
- [2026-12-02 · RTX 4060 上 QK Norm + RoPE 融合命中与开关对照](experiments/2026-12-02-rtx4060-qk-norm-rope-fusion/README.md)
- [2026-12-02 · RTX 4060 上 Qwen3-4B-AWQ 的 Marlin 小批次配置扫描](experiments/2026-12-02-rtx4060-marlin-config-sweep/README.md)
- [2026-12-02 · RTX 4060 上 Qwen3-4B-AWQ 的 LM head 归因与显存带宽](experiments/2026-12-02-rtx4060-lm-head-bandwidth/README.md)
- [2026-12-02 · RTX 4060 上的 prefill、混合批次与 Marlin 尾块对照](experiments/2026-12-02-rtx4060-prefill-mixed/README.md)
- [2026-12-03 · RTX 4060 上 Qwen3-4B-AWQ 长 prefill 的 Marlin 与反量化对照](experiments/2026-12-03-rtx4060-awq-prefill/README.md)
- [2026-12-03 · RTX 4060 上 Qwen3-4B-AWQ 的 INT8 LM head](experiments/2026-12-03-rtx4060-lm-head-int8/README.md)
- [2026-12-03 · RTX 4060 上 INT8 LM head 的在线负载边界](experiments/2026-12-03-rtx4060-int8-head-serving/README.md)
- [2026-12-03 · RTX 4060 上 INT8 LM head 的 8 行与 12 行门槛对照](experiments/2026-12-03-rtx4060-int8-head-rows12/README.md)
- [2026-12-03 · RTX 4060 固定显存下 INT8 LM head 的混合流量对照](experiments/2026-12-03-rtx4060-int8-head-mixed/README.md)
- [2026-12-03 · 6 请求/秒混合负载的 LM head 与 KV 容量消融](experiments/2026-12-03-rtx4060-lm-head-kv-ablation/README.md)
- [2026-12-03 · RTX 4060 上共享 Marlin INT8 权重与 Triton 直接查表](experiments/2026-12-03-rtx4060-shared-int8-head/README.md)
- [2026-12-03 · RTX 4060 上 EAGLE-3 的中英文问答与混合回放](experiments/2026-12-03-rtx4060-eagle3-71275/README.md)
- [2026-12-06 · RTX 4060 上无损输入共享 INT8 的同 KV 容量回放](experiments/2026-12-06-rtx4060-exact-head-equal-kv/README.md)
- [2026-12-06 · RTX 4060 上无损输入共享 INT8 的同日 KV 容量消融](experiments/2026-12-06-rtx4060-exact-head-kv-ablation/README.md)
- [2026-12-07 · RTX 4060 上 Qwen3-4B-AWQ 的混合流量与达标吞吐扫描](experiments/2026-12-07-rtx4060-mixed-slo-goodput/README.md)
- [2026-12-07 · RTX 4060 上无损共享 INT8 的分块 prefill 预算对照](experiments/2026-12-07-rtx4060-chunked-prefill-budget/README.md)
- [2026-12-16 · RTX 4060 同 KV 容量与同 512 预算下的 FP16／无损共享 INT8 对照](experiments/2026-12-16-rtx4060-exact-shared-fp16-b512/README.md)
- [2026-12-16 · CUDA online INT8 group-128 上游候选验证与提交决定](experiments/2026-12-16-rtx4060-online-int8-pr-validation/README.md)
