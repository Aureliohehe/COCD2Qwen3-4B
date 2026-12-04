# 在 RTX 4060 Laptop 上复现 EAGLE-3 吞吐回退

[vLLM #71275](https://github.com/vllm-project/vllm/issues/71275) 报告在 L4 上用 Qwen3-4B BF16 和 EAGLE-3 处理中文 RAG 时，吞吐随并发增加而回退。这里测试现有 Qwen3-4B-AWQ 在 RTX 4060 Laptop（8 GiB、SM89）上的表现。

- vLLM 0.34.0，模型快照 `74d4bd2bd4bff9cafc9345221320bffb08b406a3`，草稿快照 `fd331e59626c8e95c392381a16ee59d518727fbb`，草稿长度 3。
- 目标模型、FlashAttention、CUDA Graph、768 MiB KV 分配和输入固定，关闭前缀缓存。两个方案分别启动，避免共用 GPU。
- 英文通用问答、带资料的中文问答、使用 XGrammar 的中文 JSON 抽取各 8 条输入。英文和中文问答固定生成 64 token。JSON 在 EOS 或 128 token 时结束。
- 每种负载分别以固定 batch 1、4 运行，各三轮。吞吐为每轮实际输出 token 数除以批次墙钟时间，最终取三轮中位数。TPOT 和 TTFT 取所有请求的中位数。接受率按已接受 token 除以已提出的草稿 token 计算。平均接受长度含目标 token，即 1 加上每轮草稿验证接受的平均 token 数。
- 该实验使用进程内 `LLM.generate`，度量预热后的固定批量性能。问题原帖采用 L4 上的 HTTP 闭环负载，输入集、硬件和模型精度均有差异。

## 实测

| 负载 | Batch | 输出吞吐（token/s） | 吞吐变化 | TPOT P50（ms） | 草稿接受率 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 英文通用问答 | 1 | 72.13 → 107.24 | +48.7% | 13.37 → 8.83 | 38.7% |
| 英文通用问答 | 4 | 280.21 → 355.91 | +27.0% | 13.66 → 9.64 | 38.7% |
| 中文资料问答 | 1 | 71.31 → 57.65 | −19.2% | 13.45 → 17.16 | 5.2% |
| 中文资料问答 | 4 | 257.42 → 190.06 | −26.2% | 13.89 → 19.21 | 5.0% |
| 中文 JSON | 1 | 70.30 → 78.77 | +12.1% | 13.46 → 12.10 | 21.8% |
| 中文 JSON | 4 | 248.50 → 250.66 | +0.9% | 14.19 → 13.73 | 21.8% |

两种设置各完成 144 个请求，无 KV 抢占。保持 768 MiB 的 KV 显存分配时，开启 EAGLE-3 后，权重加载量从 2.50 GiB 增至 2.91 GiB，引擎报告的 KV 容量从 5,440 降至 5,312 token。

英文和 JSON 的逐请求贪心 token 序列一致。中文资料问答在两种 batch 下各有 21/24 条序列一致。两组各 48 条 JSON 输出全部可解析。性能复现只覆盖上述固定样本和单次引擎启动，未做独立质量评估。

复现了原帖所述的中文资料问答回退。相同 batch 下，英文和中文负载出现了相反的收益，说明只按 batch size 选择草稿长度无法覆盖这组负载。这个结果给出了继续检验按接受率控制草稿开关的基线。 [指标与逐轮范围](data/summary.json) · [原始数据和日志](data/)

## 复跑

先在实验的 Python 环境下载固定版本的草稿。目标模型路径可用 `VLLM_BENCH_MODEL` 覆盖，草稿路径可用 `VLLM_BENCH_DRAFT` 覆盖。

```bash
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
"$venv/bin/hf" download AngelSlim/Qwen3-4B_eagle3 config.json model.safetensors \
  --revision fd331e59626c8e95c392381a16ee59d518727fbb
out=$(mktemp -d /tmp/qwen-eagle3.XXXXXX)
bash run.sh "$out" base
bash run.sh "$out" eagle3
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
  summarize.py "$out/base.json" "$out/eagle3.json"
```

## 英文与中文交替回放

沿用同一硬件、模型、KV 分配和输入。每批提交 4 个同类请求，等待整批完成再提交下一批。两条序列均含等量英文和中文请求，一条每 4 批切换语言，另一条每批切换。每条序列重复两次，草稿模型加载后的三种策略共用进程并轮换测试顺序。

- 无草稿基线从启动时禁用 EAGLE-3。
- 固定开启每批使用 `K=3`。
- 自适应首批使用 `K=3`。如果上一批测得的平均接受长度低于 issue 建议的 1.5，后两批用 `K=0`，再用 `K=3` 探测一批。控制器只读取上一批草稿计数，输入语言只用于事后统计。
- 固定 `K=0` 保持草稿模型加载，用于测量现有关闭路径的开销。

实验通过 vLLM 的动态草稿长度查找表在批间切换，不修改 vLLM 源码。每批核对草稿计数，吞吐计入控制器和计数快照的墙钟时间。这是批间策略的验证，尚未覆盖同批混合请求或批内切换。

| 策略 | 每 4 批切换，吞吐（token/s） | 每批切换，吞吐（token/s） |
| --- | ---: | ---: |
| 无草稿基线 | 269.39 | 270.47 |
| 固定开启 | 248.55（−7.7%） | 246.22（−9.0%） |
| 自适应 | 250.34（−7.1%） | 231.83（−14.3%） |
| 加载草稿，固定 `K=0` | 239.13（−11.2%） | 238.28（−11.9%） |

两条序列各运行两轮。吞吐取两轮中位数，括号为同轮相对无草稿基线的变化率中位数。四种策略合计完成 896 个请求，均无 KV 抢占。

每 4 批切换时，自适应将中文 TPOT P50 从固定开启的 18.80 ms 降至 17.10 ms，无草稿基线为 13.64 ms。每批切换时，自适应在 12 批英文中关闭了 6 批，在 12 批中文中仍开启了 6 批。英文 TPOT P50 从固定开启的 9.68 ms 升至 14.16 ms。控制器每批用时中位数为 5.3–5.6 µs，计数快照另计入总墙钟时间。

固定 `K=0` 的草稿计数为零，但 vLLM 仍执行草稿前向以同步草稿 KV。自适应在分段序列只略快于固定开启，在逐批切换的序列更慢。结果保留了启停滞后、定期探测和草稿 KV 维护带来的实际开销。 [vLLM 的 K=0 路径](https://github.com/vllm-project/vllm/blob/c98998bb4eaf8f9f6f5f056b9c5a2effe5a3eef2/vllm/v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py#L339-L375) · [逐轮汇总](data/mixed-summary.json) · [原始数据和日志](data/)

```bash
bash run.sh "$out" mixed-base
bash run.sh "$out" mixed-eagle3
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
  summarize_mixed.py "$out/mixed-base.json" "$out/mixed-eagle3.json"
```
