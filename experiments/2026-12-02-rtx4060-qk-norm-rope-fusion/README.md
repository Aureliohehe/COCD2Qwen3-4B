# QK Norm + RoPE 融合开关对照

2026-12-02，在 RTX 4060 Laptop GPU（SM89）上验证 Qwen3-4B-AWQ 的 `enable_qk_norm_rope_fusion`。沿用 vLLM 0.34.0、PyTorch 2.14.0+cu132、Triton 3.8.0 及模型快照 `74d4bd2bd4bff9cafc9345221320bffb08b406a3`，通过 `LLM.generate` 保留 torch.compile、CUDA Graph、FlashAttention 2 和 Marlin。原始实验背景见[推理基线](../2026-12-02-rtx4060-qwen3-4b-awq/README.md)。

## 对照口径

- 开关两组都显式使用 `custom_ops=["none", "+rotary_embedding"]`。vLLM 在开启融合时会自动加入 `+rotary_embedding`，因此将它固定在两组，可以隔离融合开关的影响。这个关闭组与最早部署实验的默认旋转算子配置有差异。
- 固定输入为种子 0 的 512 个合成 token，贪心生成，忽略 EOS。保持 `max_num_seqs=2`、`max_model_len=4096`、显存配额 0.65，禁用前缀缓存。
- 命中验证单独采 batch 2、每条 32 个输出 token 的 CUDA trace。计时场景为 batch 1 和 2、每条 128 个输出 token，每组预热 3 次、计时 10 次。三轮配对顺序为关→开、开→关、关→开。冷启动、编译和采 trace 均在计时外。

## 融合命中

开启组日志中有 3 次 Pass 调用，分别匹配 `1、1、0` 个位置。启用组 CUDA trace 记录了 **1152** 次 `fusedQKNormRopeKernel`，关闭组记录了 1152 次 Q/K RMSNorm 和 1152 次独立 RoPE。两组探针生成的 64 个 token 完全一致。

| 单批 CUDA trace | 关闭 | 开启 |
|---|---:|---:|
| Q/K RMSNorm 与 RoPE 路径累计时间 | 11.383 ms | 6.538 ms |
| 路径内 GPU Kernel launch 数 | 2304 | 1152 |

路径 GPU 时间减少 **42.6%**。关闭组的两个 Inductor RMSNorm 符号通过生成代码里的 Q/K 输出缓冲区与下游 RoPE 调用确认。两次 profiler 回放的累计时间受其他 Kernel 和 GPU 状态影响，整批收益以独立计时为准。 [命中汇总](probe-summary.json) · [Inductor 生成代码片段](inductor-evidence.txt) · [原始日志和 trace](probe/)

## 单算子数值检查

复用现有测试的 FP16 容差 `atol=0.002, rtol=0.002`。取模型第 0 和第 35 层实际 Q/K norm 权重，使用随机 FP16 QKV 和覆盖 0–4095 的位置，分别测 1、2、512、1024 token，共 8 组。

- 融合结果在所有形状上通过独立 FP32 计算参考（输出转 FP16）的容差检查，Q/K 最大绝对差均为 0.0078125。V 在所有案例中逐元素一致。
- 相对独立的 FP16 vLLM RMSNorm + RoPE 路径，Q 有 138 / 12,607,488、K 有 66 / 3,151,872 个元素超出同一容差。两条路径的中间舍入位置不同，融合结果在这些实验中更接近 FP32 参考。现有部署环境未安装 pytest，此处用独立脚本调用同一 CUDA 自定义算子。
- 这是算子数值检查和短生成探针，模型质量需要单独评估。 [数值结果](numerics.json) · [检查脚本](check_numerics.py)

## 独立计时结果

P50 和 P95 单位为秒，吞吐单位为输出 token/s。表中降幅按 `1 − P50(开) / P50(关)` 计算，正值表示开启组更快。

| 轮次 | Batch | P50 关 / 开 | P50 降幅 | P95 关 / 开 | 吞吐 关 / 开 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 2.006 / 2.011 | −0.28% | 2.125 / 2.024 | 63.04 / 63.68 |
| 1 | 2 | 2.220 / 2.259 | −1.73% | 2.260 / 2.363 | 115.03 / 112.58 |
| 2 | 1 | 2.015 / 2.015 | +0.02% | 2.072 / 2.066 | 63.21 / 63.52 |
| 2 | 2 | 2.261 / 2.235 | +1.17% | 2.349 / 2.250 | 112.73 / 114.48 |
| 3 | 1 | 1.992 / 1.977 | +0.72% | 2.052 / 2.022 | 63.98 / 64.54 |
| 3 | 2 | 2.216 / 2.218 | −0.11% | 2.354 / 2.228 | 114.15 / 115.46 |

两档 batch 的 P50 效果均随轮次变号。Batch 1 的吞吐和 P95 在这三轮略有改善，每组只有 10 个计时样本，尾延迟需要更多样本复核。探针中省下的 4.845 ms 约为关闭组累计 GPU Kernel 时间的 0.51%，收益量级与整批波动接近。在当前负载下，实验确认现有融合路径可以运行，并观察到局部节省，尚未发现值得单独修改的性能或正确性缺陷。 [配对汇总](latency-summary.csv) · [第 1 轮](pair-1/) · [第 2 轮](pair-2/) · [第 3 轮](pair-3/)

## 复跑

从本目录启动。默认使用 `/root/.venvs/vllm` 和本地模型缓存，可用 `VLLM_BENCH_ENV` 和 `VLLM_BENCH_MODEL` 覆盖。GPU 实验和编译缓存写入新建的临时目录。

```bash
out=$(mktemp -d /tmp/qwen3-qk-rope.XXXXXX)
cp probe.py summarize.py "$out/"
bash run.sh "$out" probe
bash run.sh "$out" timing
vllm_env=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
uv run --no-project --python "$vllm_env/bin/python" "$vllm_env/bin/python" \
  "$out/summarize.py" timing > "$out/latency-summary.csv"
```

[数值检查脚本](check_numerics.py)接受模型快照目录作为唯一参数。
