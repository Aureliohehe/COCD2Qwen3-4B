# 让输入嵌入与 LM head 共用一份 Marlin INT8 权重

前一版在绑定的 FP16 embedding 旁增加了一份 Marlin INT8 head。共享版用自实现的 Triton kernel 直接从 Marlin 的打包矩阵查词表，输出投影继续调用 Marlin W8A16。模型只保留打包 INT8、组 128 的 FP16 scale 和两张小型逆置换表。加载阶段先构造这些缓冲，再清除 embedding 与 LM head 上指向原 FP16 权重的引用。范围为单卡、TP=1、所测 Qwen3-4B-AWQ 快照。

## 两种共享布局的对照

行优先 INT8 可以直接读取词嵌入。本实验先写了相应的 Triton GEMV，将反量化和归约合在一个 kernel。batch 1 的中位数为 2.43 ms，FP16 为 3.55 ms；batch 4 时行优先 GEMV 为 4.89 ms，FP16 为 3.90 ms。它的投影在目标批量增长后失去收益，因此选择保留 Marlin 的打包布局，改写词嵌入查表。

新 kernel 在 GPU 内从逻辑坐标找到打包的 32 位字，移位并截取目标 INT8 码，从同一份 scale 缓冲取对应的组 scale，直接写出请求 token 的 FP16 向量。两张逆置换表共 2,176 字节。查表产生的临时输出与请求中的 token 数成比例，投影也继续使用同一打包权重。生成的 PTX 中可见设备加载、位运算和成对 FP16 乘法（`mul.f16x2`）。

采用真实权重检查了 4,352 个词表行，包含头尾各 128 行、随机行和有偏移的 token 视图；对量化后的行优先参考逐元素一致。与原 FP16 embedding 的抽样最大绝对误差为 0.000766。单 token 查表从 2.70 增到 4.26 µs；1024 token 从 51.87 增到 300.86 µs。CPU 上的索引准备、模型加载和 JIT 均在计时外。该取舍使整个 FP16 词表副本得以释放。 [核函数数据](data/results.json) · [查表数据](data/lookup.json)

## 整模型结果

RTX 4060 Laptop GPU、vLLM 0.34.0、固定模型快照 `74d4bd2bd4bff9cafc9345221320bffb08b406a3`，同一显存预算 0.64，最大上下文 1024，最多 8 个并行序列。使用 torch.compile 和 CUDA Graph。每种方案独立启动一次，预热后测 batch 1 和 8，各六次，每个请求生成 48 token。

| 实现 | 输入/输出权重驻留 | 模型加载显存 | 可用 KV token | Batch 1 ITL P50 | Batch 8 ITL P50 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原 FP16 共享 | 741.9 MiB | 2.50 GiB | 12,288 | 17.17 ms | 17.41 ms |
| FP16 输入 + INT8 输出副本 | 1118.6 MiB | 2.87 GiB | 9,728 | 15.06 ms | 15.60 ms |
| 共享 Marlin INT8 | 376.7 MiB | 2.15 GiB | 17,408 | 15.03 ms | 15.54 ms |

共享版较双份方案减少 741.9 MiB 的词表权重驻留。单独的 KV 容量来自引擎动态分配，包含启动 profiling 和分配器影响。三种方案在固定 ARC-Challenge 子集都答对 109/128；共享版与 FP16 有一个选择不同，两次均答错。同一测试仅验证该有限质量样本。 [模型日志和逐请求输出](data/model/)

## 固定显存混合负载

在独立 INT8 输出副本与共享版之间重放三组相同的 6 请求/秒到达序列。两者均使用 0.64 GPU 显存预算、2,048 最大上下文及最多 12 个并行请求；旧版门槛固定为 12。两组的实际 INT8 投影占比均为 100%。

| 轮次 | 长请求 P95 TTFT（秒） | 输出吞吐（token/s） | 抢占次数 |
| ---: | ---: | ---: | ---: |
| 1 | 13.28 → 10.83 | 101.8 → 111.3 | 0 → 0 |
| 2 | 13.33 → 10.81 | 102.1 → 111.5 | 0 → 0 |
| 3 | 13.85 → 10.79 | 99.6 → 113.9 | 3 → 0 |

三轮长请求 P95 TTFT 降低 18.4%–22.1%，输出吞吐提高 9.3%–14.3%。固定显存预算下，KV 容量从 9,728 增至 17,408 token。两种方案在该过载点的短请求达标吞吐均为零。两个方案按进程序列先后测量，数字只覆盖当前硬件与回放。 [对照汇总](data/summary.json) · [服务端原始记录](data/serving/) · [生成 PTX 摘要](data/codegen.txt)

## 保持原始 FP16 输入的对照

共享 INT8 同时改变了输入词嵌入和输出投影。为了单独检验输入量化的代价，无损输入版保留同一套 Marlin INT8 输出，并为输入词表保存每元素 5 bit 残差和按行索引的例外值。构建时以 INT8 查表结果为预测值，编码原始 BF16 权重的差值。解码时还原并转换到 FP16。全部 151,936 行、388,956,160 个 FP16 元素逐位验证一致，Marlin 打包权重与 scale 也逐位一致。

| 方案 | 输入/输出权重驻留（MiB） | 1 token 查表（µs） | 1024 token 查表（µs） |
| --- | ---: | ---: | ---: |
| FP16 输入 + INT8 输出副本 | 1118.61 | 2.78 | 53.09 |
| 共享 Marlin INT8 | 376.74 | 4.27 | 335.44 |
| 无损输入 + 共享 Marlin INT8 | 688.83 | 6.54 | 375.35 |

无损复原保留了输入查表数值，词表比独立方案少驻留 429.78 MiB。代价是更慢的查表和加载时的压缩构建。输出仍使用 INT8。 [全表压缩扫描](data/lossless.json) · [数值校验与查表实测](data/exact-lookup.json)

同一整模型配置下，无损输入版的权重加载显存为 2.45 GiB，KV 容量为 15,360 token。相对独立 INT8 输出副本，batch 1 的 ITL P50 从 15.06 变为 15.10 ms，batch 8 从 15.60 变为 15.59 ms。固定提示的贪心输出序列和 ARC-Challenge 全部 128 个选项均与独立副本一致。整模型数据来自各版本一次启动，微小步时差异只作为本次观测。 [整模型数据](data/model/exact/)

## 无损输入版在线对照

2026-12-04 重新启动三个方案，按独立副本、直接共享、无损输入共享的顺序回放同一组 6 请求/秒的三条到达序列。沿用 0.64 显存配额、2,048 最大上下文和最多 12 个并行请求。各方案的实际 INT8 投影占比均为 100%，汇总校验了逐请求到达时间及输入和输出长度。

| 方案 | KV 容量（token） | 长请求 P95 TTFT 的三轮中位数（秒） | 输出吞吐三轮中位数（token/s） | 逐轮抢占次数 |
| --- | ---: | ---: | ---: | --- |
| FP16 输入 + INT8 输出副本 | 9,728 | 8.70 | 132.5 | 0 / 0 / 3 |
| 直接共享 Marlin INT8 | 17,408 | 6.87 | 143.6 | 0 / 0 / 0 |
| 无损输入 + 共享 Marlin INT8 | 14,848 | 6.82 | 141.9 | 0 / 0 / 0 |

相对独立副本，无损输入版各轮长请求 P95 TTFT 下降 15.7%–22.0%，输出吞吐提高 4.7%–12.2%。相对直接共享版，无损版逐轮的长请求 P95 TTFT 变化为 +11.0%、+1.0%、−1.7%，输出吞吐变化为 −5.1%、−1.2%、+0.5%。三个方案的短请求达标吞吐均为零。这次复测采用每方案一次启动和固定启动顺序，与上方两方案实验各自做同批配对。 [逐轮数据与日志](data/exact-online/) · [汇总](data/exact-online/summary.json)

## 复跑

用 [前一轮实验](../2026-12-03-rtx4060-lm-head-int8/README.md) 生成 `capture/hidden.safetensors`、`arc-sample.json` 与 CUPTI 绑定，然后从本目录运行。下面的 `head_out` 指前一轮实验输出。

```bash
out=$(mktemp -d /tmp/qwen3-shared-head.XXXXXX)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
export CUPTI_BINDINGS="$head_out/cupti-bindings"
bash run-kernels.sh "$out" "$head_out/capture/hidden.safetensors"
for mode in shared fp16 separate exact; do
  bash run-model.sh "$out/model/$mode" "$mode" "$head_out/arc-sample.json"
done
bash run-serving.sh "$out/serving"
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
  summarize.py "$out" > "$out/summary.json"
```
