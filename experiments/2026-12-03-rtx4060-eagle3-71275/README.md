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
