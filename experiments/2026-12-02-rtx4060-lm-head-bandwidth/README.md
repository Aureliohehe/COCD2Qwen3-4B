# Qwen3-4B-AWQ 的 LM head 归因与带宽对照

**结论。** batch 1 的 cuBLAS GEMV 和 batch 2 的 CUTLASS GEMM 均来自 LM head。对 778 MB 的同一 FP16 权重，两个矩阵乘 Kernel 冷缓存的有效读取带宽与只读对照相近。在测试的两个 decode 形状上，未发现足以支持独立 dispatch 优化的性能差距。

## 实际推理归因

在 RTX 4060 Laptop GPU（SM89）上使用 vLLM 0.34.0、PyTorch 2.14.0+cu132、Triton 3.8.0。采用 Qwen3-4B-AWQ 的本地权重快照 `74d4bd2bd4bff9cafc9345221320bffb08b406a3`，保留 FlashAttention 2、Marlin、torch.compile 和 CUDA Graph。为关联 CPU annotation 和 GPU launch，采用单进程模式。每条请求输入 512 个合成 token，贪心生成 32 个 token，禁用前缀缓存。

`compute_logits` 的实际调用使用 `UnquantizedEmbeddingMethod`。激活和权重均为 FP16，权重形状为 `[151936, 2560]`，共 777,912,320 字节。两个 batch 都有 32 次 `compute_logits` 调用，与 profiler 中的投影 launch 数一致。

| Batch | 实际输入 | 投影 Kernel | GPU Kernel 单次中位数 | 整份 trace 的 GPU Kernel 时间占比 |
|---:|---|---|---:|---:|
| 1 | 1 × 2560 | cuBLAS GEMV | 3.577 ms | 17.23% |
| 2 | 2 × 2560 | CUTLASS GEMM | 3.546 ms | 12.45% |

按 CPU profiler 区间内的 CUDA launch correlation ID 归因。 [实际调用](batch-1.observed.json) · [Batch 2 调用](batch-2.observed.json) · [归因汇总](attribution.json) · [Batch 1 trace](batch-1.trace.json.gz) · [Batch 2 trace](batch-2.trace.json.gz)

## 冷缓存带宽

从同一模型快照加载绑定的 `model.embed_tokens.weight`，按部署方式转为 FP16。使用合成激活调用 `F.linear`，确认 Kernel 名与模型 trace 完全一致。每档对 512 个输出位置通过 FP32 参考检查。只读对照用 Triton 向量读取同一权重并写分块校验和，对 8 组 launch 配置预扫后选最快配置。每轮在测量前清空 L2，换序测 5 轮，每轮 12 个样本，取轮次中位数的中位数。

| 测量 | 只读对照 | Batch 1 | Batch 2 |
|---|---:|---:|---:|
| FlashInfer CUPTI，初测 | 3.554 ms / 218.9 GB/s | 3.516 ms / 221.2 GB/s | 3.572 ms / 217.8 GB/s |
| FlashInfer CUPTI，换种子与顺序 | 3.548 ms / 219.2 GB/s | 3.533 ms / 220.2 GB/s | 3.553 ms / 218.9 GB/s |
| PyTorch Kineto，单独筛出 Graph 的目标 Kernel | 3.617 ms / 215.1 GB/s | 3.472 ms / 224.1 GB/s | 3.571 ms / 217.8 GB/s |

表中带宽按「权重字节数 ÷ Kernel 时间」计算。它是有效权重读取带宽，未直接测量 DRAM 总流量。只读对照本身含校验和计算，因此投影略快于对照仍符合测量定义。FlashInfer 两次的只读首轮均约为 8.6 ms，后四轮均在 3.54–3.61 ms。原始样本完整保留，报告的中位数包含首轮。Kineto 用 64 MiB 清缓存 Graph 节点单独确认结果，未出现同样的首轮偏慢。 [总表](summary.csv) · [初测样本](bandwidth.json) · [复测样本](repeat/bandwidth.json) · [Kineto 样本](kineto/bandwidth.json)

## 复跑

默认使用 `/root/.venvs/vllm` 和本地 Qwen3-4B-AWQ 快照，可用 `VLLM_BENCH_ENV` 和 `VLLM_BENCH_MODEL` 覆盖。源码与已部署依赖无需修改，CUPTI 绑定安装在实验目录。

```bash
out=$(mktemp -d /tmp/qwen3-lm-head.XXXXXX)
cp capture.py benchmark.py attribute.py summarize.py "$out/"
bash run_capture.sh "$out"

venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
uv pip install --python "$venv/bin/python" --target "$out/cupti-bindings" \
  --no-deps cupti-python==13.2.0
bash run_benchmark.sh "$out"

for phase in repeat kineto; do
  mkdir "$out/$phase"
  cp "$out"/batch-*.observed.json "$out/$phase/"
done
CUPTI_BINDINGS="$out/cupti-bindings" BENCH_SCRIPT="$out/benchmark.py" BENCH_SEED=1 \
  bash run_benchmark.sh "$out/repeat"
BENCH_TIMER=kineto BENCH_SCRIPT="$out/benchmark.py" BENCH_SEED=2 \
  bash run_benchmark.sh "$out/kineto"

uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
  "$out/attribute.py" "$out" > "$out/attribution.json"
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
  "$out/summarize.py" "$out" > "$out/summary.csv"
```
