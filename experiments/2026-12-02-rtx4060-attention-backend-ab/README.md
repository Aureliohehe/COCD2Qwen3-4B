# FlashAttention 2 与 Triton Attention 配对 A/B

2026-12-02 在 RTX 4060 Laptop（SM89）上实测 Qwen3-4B-AWQ 的 decode forward。目标是判断 [上一轮实验](../2026-12-02-rtx4060-attention-decode/README.md)中 batch 2、KV 3584 的热点能否通过切换 vLLM Attention 后端稳定改善。

## 测量方法

沿用 vLLM 0.34.0、PyTorch 2.14.0+cu132、Triton 3.8.0，以及真实 AWQ 权重快照 `74d4bd2bd4bff9cafc9345221320bffb08b406a3`。每条序列每步解码 1 个 token，KV 长度固定，`max_model_len=4096`、`max_num_seqs=2`、显存配额 0.65。

三轮配对顺序依次为 FA2 → Triton、Triton → FA2、FA2 → Triton。每次启动独立进程，每个形状计时 5 组，每组 30 次 CUDA Graph 回放。第三轮在各形状计时结束后另外采 trace。每个进程以 500 ms 间隔记录整卡显存、利用率、温度和 SM 时钟。

`bench forward` 使用零初始化 KV，绕开调度、采样与部署端 torch.compile。24 个 case 的 graph/eager 相对 RMS 均为 0，这项检查在各后端内部进行。

## 配对结果

下表的比例为每轮 `1 - Triton 步时中位数 / FA2 步时中位数`，正值表示 Triton 步时更低。Attention 耗时是第三轮 trace 中的每步平均值，包含各自的 Attention 主核与归约核。

| Batch | KV tokens | 第 1 轮 | 第 2 轮 | 第 3 轮 | 第 3 轮 FA2 Attention | 第 3 轮 Triton Attention |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 3584 | +2.00% | −7.37% | +1.46% | 4.97 ms | 5.55 ms |
| 2 | 512 | −7.15% | −1.46% | −0.31% | 1.72 ms | 0.94 ms |
| 1 | 3584 | −7.76% | −0.40% | +6.72% | 2.99 ms | 2.96 ms |
| 1 | 512 | −10.06% | −0.52% | +3.96% | 1.12 ms | 0.66 ms |

主验证点的 Triton 步时变化方向随轮次反转。Triton 在 batch 2、KV 512 的第三轮 Attention trace 更快，同轮隔离 forward 的整体步时变化为 −0.31%。这些 profiler 与计时数据来自不同回放。样本组中位数的波动为 1.44%–17.46%，整卡利用率至少 90% 的采样点中温度为 57–67°C，报告的 SM 时钟为 480–2625 MHz。

主验证点未达到真实请求复核条件，长短 KV 的后端排序也未稳定反转。本轮结果支持保留现有 FA2 配置。

## 后续候选

从启用 torch.compile 的[部署基线 trace](../2026-12-02-rtx4060-qwen3-4b-awq/README.md)回查融合算子。名称同时含 `rms_norm` 和 `index_select` 的 Inductor Kernel 在 batch 1、2 中合计约占 0.95%、0.96% 的累计 GPU Kernel 时间。这是按名称分组的筛查，具体子图需用编译日志确认。 [原始 Kernel 筛查数据](fusion-spot-check.csv)

下一项可验证的候选是用正常推理入口对现有 `enable_qk_norm_rope_fusion` 做开关对照，先确认 Pass 命中，再测 SM89 上的性能和数值一致性。上游已有实现，也有 H100 上的回归记录。SM89 实验结果可用于判断是否值得进一步优化。 [vLLM 融合说明](https://github.com/vllm-project/vllm/blob/main/docs/design/fusions.md#qk-norm--rope-enable_qk_norm_rope_fusion) · [Issue #34391](https://github.com/vllm-project/vllm/issues/34391)

## 文件与复跑

- [summary.csv](summary.csv) 包含 12 条配对数据及 4 条汇总。
- [第 1 轮](pair-1/)、[第 2 轮](pair-2/)和[第 3 轮](pair-3/)包含原始 forward JSON、运行日志和 GPU 采样。第 3 轮另有两后端各 4 份 CUDA trace 及 Kernel 汇总。
- [run.sh](run.sh)、[summarize.py](summarize.py)和[inspect_fusions.py](inspect_fusions.py)分别用于复跑、生成配对表和检查前一轮部署 trace。

从本目录执行以下命令，新的测量文件和编译缓存写入临时目录。

```bash
out=$(mktemp -d /tmp/qwen3-attention-ab.XXXXXX)
bash run.sh "$out"
vllm_env=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
uv run --no-project --python "$vllm_env/bin/python" "$vllm_env/bin/python" \
  summarize.py "$out" > "$out/summary.csv"
printf '%s\n' "$out"
```
