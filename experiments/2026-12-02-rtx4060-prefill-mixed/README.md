# Qwen3-4B-AWQ 的 prefill 和混合批次边界扫描

在 RTX 4060 Laptop（SM89）上，沿用 vLLM 0.34.0、PyTorch 2.14.0+cu132、Triton 3.8.0 以及 Qwen3-4B-AWQ 快照 `74d4bd2bd4bff9cafc9345221320bffb08b406a3`。此前的小批次解码实验结果见[项目索引](../../README.md)。

## 方法

- `vllm bench forward` 加载真实 AWQ 权重，固定 `FLASH_ATTN` 后端和 KV 长度。它使用合成 token、零初始化 KV 和逐形状 CUDA Graph，隔离 GPU forward。部署的 torch.compile、请求调度与采样在这条计时路径之外。
- 扫描纯 prefill 63–65、127–129、512、2048、3584 个新 token。混合批次用同样的总 query token 数，其中一个 token 来自 KV 长度为 2048 的 decode 请求。另测 512 个新 token、总 KV 为 2048 的继续 prefill 及其混合批次。
- 每个形状计时 5 组，每组 15 次回放。CUDA profiler 另采集 3 次回放，用于合计每步的 Marlin 与 FlashAttention 时间和 launch 数。边界复测交替调整 64/65 和 128/129 的顺序。
- 按原部署设置用 `LLM.generate` 复核正常入口，保留 torch.compile 和 CUDA Graph。每条请求只生成 1 个输出 token。墙钟计时包含调用开销与首 token 生成，独立采 trace。

## 复测结果

交替顺序复测的每个 case 取 75 次 CUDA Graph 回放的中位数。表中延迟和 Marlin 时间均为每步毫秒，Marlin 时间来自另行采集的 trace。两轮中较长的形状均较慢，Marlin launch 在所有配对中由 144 增至 288。

| 批次 | 总 query token | 长形状先测，步时 | 短形状先测，步时 | 两轮 Marlin 累计耗时，短 → 长 |
| --- | --- | --- | --- | --- |
| 纯 prefill | 64 → 65 | 26.73 → 33.26（+24.4%） | 26.78 → 31.41（+17.3%） | 23.79 → 28.46 / 22.29 → 27.24 |
| 纯 prefill | 128 → 129 | 49.02 → 58.32（+19.0%） | 45.48 → 59.28（+30.3%） | 42.33 → 49.62 / 40.85 → 50.97 |
| 混合 | 64 → 65 | 33.37 → 41.38（+24.0%） | 30.76 → 34.45（+12.0%） | 23.32 → 28.85 / 22.01 → 26.24 |
| 混合 | 128 → 129 | 58.57 → 59.65（+1.8%） | 52.30 → 54.02（+3.3%） | 44.48 → 46.54 / 41.63 → 44.44 |

复测 case 的 CUDA Graph 与 eager 相对 RMS 均为 0。整卡利用率至少 90% 的采样点中，SM 时钟为 510–2610 MHz，温度为 58–70°C。混合批次的 128→129 步时差小于各 case 的样本组波动。正常入口的独立测量中，64→65 的单输出 token 请求延迟从 35.39 增至 42.55 ms，128→129 从 60.04 增至 66.82 ms。两处也观察到 Marlin launch 翻倍。Marlin 分派会先执行 64 行的整数倍，再单独处理余行，这与 trace 中新增的小 M kernel 一致。 [forward 汇总](forward-summary.csv) · [复测原始数据](confirm/) · [正常入口汇总](native-summary.json)

## Marlin padding 对照

使用四组实际投影的 K/N、合成激活和权重、FP16 激活及 group size 128 的 AWQ 权重。在可复用缓冲区中将 65 行补到 128 行、129 行补到 192 行，返回原始 M 行。CUPTI 使用 CUDA Graph 和冷 L2，三组每轮随机排序，各测 5 轮、每轮 20 次。复制组包含将有效输入复制到预先分配、尾部保持为零的缓冲区；预填充组仅计 GEMM。表中算子时间为 12 月 3 日复跑的轮中位数再取中位数。配对波动为各轮含拷贝组相对默认组的增幅范围。

| M | K × N | 默认（µs） | 预填充（µs） | 含拷贝（µs） | 含拷贝增幅 | 配对波动 | 填充与默认最大绝对差 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65 | 2560 × 6144 | 119.14 | 190.92 | 149.83 | +25.8% | +23.6%–63.8% | 0.000977 |
| 129 | 2560 × 6144 | 163.61 | 215.37 | 223.70 | +36.7% | +32.3%–40.9% | 0.000977 |
| 65 | 2560 × 19456 | 342.12 | 500.74 | 492.64 | +44.0% | +30.1%–48.1% | 0.001953 |
| 129 | 2560 × 19456 | 584.62 | 796.21 | 801.57 | +37.1% | +20.5%–52.8% | 0.001953 |
| 65 | 4096 × 2560 | 77.38 | 109.04 | 112.02 | +44.8% | +43.3%–45.4% | 0.001953 |
| 129 | 4096 × 2560 | 123.89 | 145.90 | 151.39 | +22.2% | +21.1%–27.6% | 0.001953 |
| 65 | 9728 × 2560 | 152.87 | 237.33 | 245.10 | +60.3% | +55.3%–61.9% | 0.001953 |
| 129 | 9728 × 2560 | 272.98 | 343.55 | 369.92 | +35.5% | +27.2%–37.2% | 0.001953 |

全部八组通过数值断言。默认输出相对反量化权重的 FP32 矩阵乘参考（转回 FP16）最大绝对差均为 0.001953125，检查容差为 `atol=0.012, rtol=0.02`。填充路径相对默认路径使用 `atol=0.002, rtol=0.002`。12 月 2 日的原始实验中，含拷贝的填充方案也在各形状上更慢，幅度为 23.1%–62.4%。 [原始 padding 数据](padding/) · [复跑数据和数值日志](padding-repeat/)

**结论。** Marlin 的剩余一行会触发第二次 launch，边界延迟已在正常推理入口复现。把 M 补齐到 64 的倍数在这组形状上代价更高，两次独立测量中即使预填充组也全部更慢。该策略到此收束。

## 复跑

从本目录执行。脚本默认使用本地模型快照和 `/root/.venvs/vllm`，可分别用 `VLLM_BENCH_MODEL` 和 `VLLM_BENCH_ENV` 覆盖。若 CUDA Python 的 CUPTI 绑定安装在单独目录，设置 `CUPTI_BINDINGS` 指向该目录。

```bash
out=$(mktemp -d /tmp/qwen3-prefill-mixed.XXXXXX)
cp native.py padding.py "$out/"
bash run_forward.sh "$out" scan
bash run_forward.sh "$out" confirm
bash run_native.sh "$out"
bash run_padding.sh "$out"
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
  summarize.py "$out" > "$out/forward-summary.csv"
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
  summarize.py "$out" native > "$out/native-summary.json"
```
