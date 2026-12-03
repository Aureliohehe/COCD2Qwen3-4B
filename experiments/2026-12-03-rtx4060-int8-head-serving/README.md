# RTX 4060 上 INT8 LM head 的在线负载边界

复用 Qwen3-4B-AWQ 的 [INT8 LM head 原型](../2026-12-03-rtx4060-lm-head-int8/README.md)。组大小为 128 的 INT8 权重在启动时从原 FP16 权重生成，投影行数不超过 8 时使用 INT8，其余用 FP16。两个服务都用同一个 checkpoint、vLLM 0.34.0、RTX 4060 Laptop GPU（8 GiB）、FlashAttention 2 和默认 torch.compile/CUDA Graph。最长上下文 2048，最多 12 个并行序列，每步最多 1024 个调度 token，关闭前缀缓存。

## 方法

| 口径 | 控制方式 |
| --- | --- |
| 等 KV | 两组都设置 `--kv-cache-memory-bytes 1321205760`，用于比较 head 路径对同等 KV 容量下的影响。 |
| 等显存 | 两组都设置 `--gpu-memory-utilization 0.64`，由引擎根据启动 profiling 分配剩余显存给 KV。 |

每个口径先后启动两个本地 HTTP 服务，等 KV 按 FP16 → INT8，等显存按 INT8 → FP16。每个数据点用同一固定种子的 6 秒到达序列，测量到最后一个响应 token。每个服务预热两类请求后，再按相同顺序回放六个负载点。

- 短请求输入 48–96 个 token，固定生成 24 个 token，到达率 4、12、22 请求/秒。SLO 为 TTFT ≤ 300 ms 且每请求平均 ITL ≤ 45 ms。
- 混合请求每三条包含一条 1250–1800 输入 token、96 输出 token 的长请求，其余同短请求。到达率 1.5、4、8 请求/秒。SLO 为 TTFT ≤ 1500 ms 且每请求平均 ITL ≤ 75 ms。
- 有效吞吐是达到两个 SLO 的请求数除以从开始发送到排空的时长（至少 6 秒）。TTFT 和逐 token 间隔由客户端 SSE 中的实际 token ID 计时。平均排队时间和抢占次数来自服务端 Prometheus 的场景前后差量。
- 实验 worker 为两条路径都记录 logits 投影行数，计数读取在每个场景前后进行。计数包括生成首 token 的投影，反映 head 调用比例。首轮等 KV FP16 的整卡 GPU 采样从回放中途开始。

每个点只有一次合成负载回放。曲线用于定位需要复测的区间，尤其低速混合点每组只有 9 个请求。

## 结果

[有效吞吐曲线](goodput.png) · [全部 24 个测试点与队列指标](summary.csv)

| 口径 | 负载 | FP16 → INT8 | INT8 调用占比 |
| --- | --- | --- | ---: |
| 等 KV | 短，4 请求/秒 | ITL 中位数 17.05 → 15.11 ms，有效吞吐 3.73 → 3.76 请求/秒 | 100% |
| 等 KV | 短，12 请求/秒 | 有效吞吐 9.92 → 9.53 请求/秒 | 69.7% |
| 等 KV | 短，22 请求/秒 | 输出吞吐 320.8 → 319.7 token/秒 | 13.5% |
| 等 KV | 混合，8 请求/秒 | P95 TTFT 15.69 → 14.54 秒，抢占 3 → 3 次 | 77.5% |
| 等显存 | 短，12 请求/秒 | 有效吞吐 9.10 → 10.02 请求/秒 | 70.0% |
| 等显存 | 混合，4 请求/秒 | P95 TTFT 2.29 → 3.44 秒，有效吞吐 0.48 → 0.64 请求/秒 | 69.7% |
| 等显存 | 混合，8 请求/秒 | P95 TTFT 12.48 → 14.44 秒，抢占 0 → 3 次 | 58.9% |

等 KV 时两组都是 8,960 token。等显存时 FP16 可分配 14,848 个 KV token，INT8 可分配 11,776 个，少 3,072 个（20.7%）。混合高负载的 P95 TTFT 在等 KV 时下降，等显存时上升并出现额外抢占，说明需要把 KV 容量和局部加速一起评估。混合 4 请求/秒时，达标请求数量与 P95 TTFT 的变化方向不同。短请求 12 请求/秒点的有效吞吐方向也随口径改变。这轮数据定位了压力区间，尚无法确定稳定的吞吐交叉点。

## 超过 8 行的算子补测

复用前一轮采集的 FP16 decode 激活，将 batch 8 和 batch 4 的真实 hidden states 合并。用现有 Marlin W8A16 路径在 CUDA Graph 冷 L2 下补测，五轮交替先后顺序，每轮 16 次回放。9 行时，FP16 与 INT8 的延迟中位数为 3.74 → 1.75 ms；12 行时为 4.61 → 1.86 ms。两档均通过抽样 FP32 参考校验。结果支持把允许的 INT8 投影行数扩到 12 后做在线 A/B。现有服务曲线始终使用 8 行的原型。 [原始样本](shape-probe/results.json)

## 复跑

从本目录执行。脚本默认使用本地模型快照和 `/root/.venvs/vllm`，可分别用 `VLLM_BENCH_MODEL` 和 `VLLM_BENCH_ENV` 覆盖。

```bash
out=$(mktemp -d /tmp/qwen3-head-serving.XXXXXX)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
bash run-suite.sh "$out"
uv run --no-project --with matplotlib==3.11.2 --python "$venv/bin/python" \
  python summarize.py "$out" --plot "$out/goodput.png"
```

补测可使用上一轮实验在 `capture/hidden.safetensors` 中生成的激活。先按上一轮说明准备同一 `venv` 和 CUPTI 绑定，再执行以下命令。`head_out` 为上一轮实验的输出目录。

```bash
head_src=$(realpath ../2026-12-03-rtx4060-lm-head-int8)
model=${VLLM_BENCH_MODEL:-/root/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}
site=$(find "$venv/lib" -maxdepth 2 -name site-packages -print -quit)
PYTHONPATH="$head_src:${CUPTI_BINDINGS:-$head_out/cupti-bindings}" \
LD_LIBRARY_PATH="$site/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
    head_shape_probe.py "$model" "$head_out/capture/hidden.safetensors" "$out/shape-probe.json"
```
