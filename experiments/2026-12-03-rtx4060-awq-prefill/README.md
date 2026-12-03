# Qwen3-4B-AWQ 长 prefill 的 Marlin 与反量化对照

在 RTX 4060 Laptop GPU（SM89，8 GiB）上，Marlin 在全部 24 组长 prefill 对照中取得最低延迟中位数。每组最快的反量化方案仍慢 10.8%–58.1%。在已测形状内没有出现足以支持按 M 切换的交叉点。

## 测量口径

- 从同一个实际模型快照 `74d4bd2bd4bff9cafc9345221320bffb08b406a3` 加载第 0、35 层的 INT4 权重、零点和 scale。QKV、gate/up 按正常推理的合并顺序拼接。每档 M 使用同一组随机 FP16 激活。
- 使用部署环境的 vLLM 0.34.0、PyTorch 2.14.0+cu132、Triton 3.8.0、FlashInfer 0.7.3、CUPTI 13.2.0 和驱动 616.56。源码工作区为 `c98998bb4e`，执行的是部署包中的 kernel。
- Marlin 调用正常的 `AutoAWQMarlinLinearMethod`。另外两组分别使用 CUDA 和 Triton 的 AWQ 反量化，然后调用相同的 `torch.matmul`。计时包含整次反量化与 GEMM。Marlin 权重预处理、激活生成和校验放在计时外。
- CUDA Graph 回放使用 CUPTI 计时，回放前清空 L2。每个形状测 5 轮，每轮随机调整三组顺序，每组 20 次回放。单元格使用轮中位数的中位数。`summary.csv` 另给出同轮候选相对 Marlin 的变化范围和按 `2MKN / 秒` 计算的有效 TFLOP/s。
- 校验取 16 行、跨投影均匀选取的 512 列，独立解包和计算 FP32 参考，关闭 TF32，使用 `atol=0.005, rtol=0.01`。显存是单次 eager 调用相对 PyTorch 已分配显存的峰值增量，含输出和反量化中间张量。

## 结果

两层、四组实际投影、三档 M 共 24 组。对每组分别比较 CUDA 和 Triton 反量化，48 次候选比较中，中位数均更慢，幅度为 10.8%–78.3%。240 个逐轮配对里，有 1 个配对出现反转。两个候选的 eager 峰值增量较 Marlin 多 18.1–94.5 MiB。72 个算子输出全部通过采样参考比较，Marlin 与反量化候选的最大绝对误差分别为 0.00613 和 0.01394。

下表取每组中较快的反量化实现，列出已测最大的 M（3584）。数值为毫秒，完整结果覆盖 M=512、2048、3584。

| 层 | 投影 | K × N | Marlin | 最快反量化 + GEMM | 延迟增幅 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 0 | QKV | 2560 × 6144 | 5.72 | 7.16（CUDA） | +25.2% |
| 0 | Gate/Up | 2560 × 19456 | 18.90 | 21.22（Triton） | +12.3% |
| 0 | O | 4096 × 2560 | 3.83 | 4.32（Triton） | +12.9% |
| 0 | Down | 9728 × 2560 | 10.36 | 12.72（Triton） | +22.9% |
| 35 | QKV | 2560 × 6144 | 5.83 | 7.57（Triton） | +29.9% |
| 35 | Gate/Up | 2560 × 19456 | 22.38 | 24.79（CUDA） | +10.8% |
| 35 | O | 4096 × 2560 | 3.68 | 4.88（Triton） | +32.3% |
| 35 | Down | 9728 × 2560 | 9.67 | 11.52（Triton） | +19.1% |

当前结果支持保留 Marlin。由于算子对照未达到切换条件，实验停在 GPU 线性层级。该范围使用真实权重、合成激活，结论覆盖此 GPU 和所测形状。 [汇总表](summary.csv) · [第 0 层原始样本](layer-0/results.json) · [第 35 层原始样本](layer-35/results.json)

## 复跑

从本目录执行，默认使用本地权重和 `/root/.venvs/vllm`。环境与模型位置分别由 `VLLM_BENCH_ENV` 和 `VLLM_BENCH_MODEL` 覆盖。

```bash
out=$(mktemp -d /tmp/qwen3-awq-prefill.XXXXXX)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
uv pip install --python "$venv/bin/python" --target "$out/cupti-bindings" \
  --no-deps cupti-python==13.2.0
export CUPTI_BINDINGS="$out/cupti-bindings"
bash run-kernel.sh "$out/layer-0"
bash run-kernel.sh "$out/layer-35" --layer 35 --seed 1
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
  summarize.py "$out/layer-0/results.json" "$out/layer-35/results.json" > "$out/summary.csv"
```
