# FlashAttention 2 decode 的 KV 长度扫描

2026-12-02 在 RTX 4060 Laptop GPU（SM89）上测量 Qwen3-4B-AWQ 单 token decode step。首轮覆盖 6 个形状，复测交换了运行顺序，并为 batch 1 加测 KV 2560、3072。模型与 GPU 环境沿用[首轮推理基线](../2026-12-02-rtx4060-qwen3-4b-awq/README.md)。

## 方法

- vLLM 0.34.0，Torch 2.14.0+cu132，Triton 3.8.0，使用同一模型快照的真实权重。日志确认 `FLASH_ATTN`（FlashAttention 2）和 Marlin。
- 单 GPU，`max_model_len=4096`，`max_num_seqs=2`，显存配额 0.65，关闭前缀缓存及 KV 长度扰动。KV 长度包含当前 query token。
- `vllm bench forward` 用零初始化 KV 和合成 token，绕过请求调度与采样。它关闭服务的 torch.compile 和 CUDA Graph 配置，随后用自身的逐形状 CUDA Graph 进行计时。该结果反映隔离的 GPU forward，部署端数据另见首轮推理基线。
- 首轮每个形状 10 组，每组 100 次回放。复测每个形状 5 组，每组 30 次。Kernel 统计来自各形状独立的 3 次 profiler 回放。两轮所有形状的 graph/eager 输出相对 RMS 均为 0。

## 首轮结果

主核和合并核耗时为每步 GPU 时间。合计占比以 trace 中本次 forward 的累计 GPU 活动时间为分母。步时来自关闭 profiler 时的 CUDA event。

| Batch | KV tokens | 步时中位数 | 主核 | 合并核 | 两核合计占比 | 主核 grid |
|---:|---:|---:|---:|---:|---:|---|
| 1 | 512 | 11.44 ms | 0.663 ms | 0.107 ms | 7.37% | 1 × 4 × 8 |
| 1 | 2048 | 12.66 ms | 1.574 ms | 0.133 ms | 13.01% | 1 × 6 × 8 |
| 1 | 3584 | 13.37 ms | 3.479 ms | 0.125 ms | 25.65% | 1 × 6 × 8 |
| 2 | 512 | 11.75 ms | 0.981 ms | 0.112 ms | 9.22% | 1 × 2 × 16 |
| 2 | 2048 | 13.12 ms | 2.979 ms | 0.113 ms | 24.02% | 1 × 3 × 16 |
| 2 | 3584 | 15.09 ms | 4.894 ms | 0.162 ms | 34.99% | 1 × 3 × 16 |

## 复测与候选方向

- Batch 2、KV 3584 在复测中为 **16.99 ms/步**，主核与合并核累计 **5.394 ms**，占 **35.54%**。两轮均显示该形状的 Attention 是主要非 GEMM 热点。
- 两种 batch 在 KV 2048 和 3584 的主核 grid 各自一致。Batch 1 的中间点 2560 使用 5 个 splits，3072 回到 6 个，而首轮和复测的两端均为 6 个。复测的 batch 1 主核耗时在首个 2048、2560、3072、3584 的测量中分别为 2.054、2.473、2.643、2.702 ms，尚无可复现的突变能归因于 split 切换。split 数按已启动合并核时的 grid.y 读取。 [FA2 launch 源码](https://github.com/vllm-project/flash-attention/blob/1b32c5caf71f5183248bdeda0855d4669b1d8744/csrc/flash_attn/src/flash_fwd_launch_template.h#L107)
- 首轮各形状的样本中位数波动为 10.49%–16.83%，复测为 2.33%–7.52%。这组数据适合定位热点，较小的性能差异需要交替 A/B 复核。KV cache 写入在两轮每步约 0.06–0.09 ms，当前优先级较低。
- 候选问题是 **SM89 上小批次、长 KV decode 的 Attention 路径**。先在相同形状下比较 `FLASH_ATTN` 和 vLLM 内的 `TRITON_ATTN`，再用真实 KV 的推理 workload 核验。若结果指向 FA2 内部 split 或 tile 选择，继续核对 vLLM 调用层与 FlashAttention 依赖的代码归属。上游 #68443 有 SM89 的相关测量和明确改动建议，讨论的工作负载是 prefill。 [vLLM Issue #68443](https://github.com/vllm-project/vllm/issues/68443)

## 文件与复跑

- [summary.csv](summary.csv) 保存两轮共 16 条结果。
- 首轮的[原始数据](forward.json)、[运行日志](run.log)、[GPU 采样](gpu.csv)和[CUDA trace](trace/)。
- 复测的[原始数据](confirmation/forward.json)、[运行日志](confirmation/run.log)、[GPU 采样](confirmation/gpu.csv)和[CUDA trace](confirmation/trace/)。

在本目录运行下列命令，新结果写入临时目录。默认使用 `/root/.venvs/vllm` 和本地模型快照，可用 `VLLM_BENCH_ENV` 和 `VLLM_BENCH_MODEL` 覆盖。

```bash
output_dir=$(mktemp -d /tmp/qwen3-attention-decode.XXXXXX)
mkdir "$output_dir/confirmation"
bash run.sh "$output_dir"
bash confirm.sh "$output_dir/confirmation"
vllm_env=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
uv run --no-project --python "$vllm_env/bin/python" "$vllm_env/bin/python" \
  summarize.py "$output_dir" > "$output_dir/summary.csv"
```

[汇总脚本](summarize.py)可直接用归档数据重建 `summary.csv`。
