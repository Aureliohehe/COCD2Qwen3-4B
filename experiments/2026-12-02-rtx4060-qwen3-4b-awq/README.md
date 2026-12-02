# Qwen3-4B-AWQ 推理基线与 CUDA profiling

实验日期为 2026-12-02（UTC+8）。目标是测量小批次离线推理的延迟和吞吐，并确认启用 Top-K/Top-P 时实际运行的 GPU 算子。

## 环境与数据来源

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，SM89，8188 MiB，驱动 616.56 |
| Python 环境 | `/root/.venvs/vllm`，Python 3.12.14 |
| 依赖 | vLLM 0.34.0、PyTorch 2.14.0+cu132、Triton 3.8.0 |
| 模型 | `Qwen/Qwen3-4B-AWQ`，本地缓存快照 `74d4bd2bd4bff9cafc9345221320bffb08b406a3` |
| 输入 | NumPy 随机数种子 0，从 token ID 区间 `[0, 10000)` 生成两个长度为 512 的输入 |
| 引擎 | `max_model_len=4096`、`max_num_seqs=2`、`gpu_memory_utilization=0.65`，禁用前缀缓存，保留 CUDA Graph |

部署启动命令来自 shell 历史，GPU 显存配额原为 `0.75`。在当时空闲显存下，用 `0.65` 和本地模型缓存复跑，保留了[本次启动日志](startup.log)。日志记录 AutoAWQ 选择 Marlin、Attention 选择 FlashAttention 2、FlashInfer 的 Top-K/Top-P 采样回退。

```bash
vllm serve Qwen/Qwen3-4B-AWQ \
  --host 127.0.0.1 \
  --max-model-len 4096 \
  --max-num-seqs 2 \
  --gpu-memory-utilization 0.75
```

## 推理基线

通过 `LLM.generate` 每组预热 5 次，计时 20 次，每个请求固定生成 128 个 token 并忽略 EOS。吞吐以每批的输出 token 总数除以平均延迟计算。计时期间 profiler 关闭。

| 采样设置 | Batch | 平均延迟 | P50 | P95 | 输出吞吐 | 整卡显存峰值 |
|---|---:|---:|---:|---:|---:|---:|
| temperature 1.0，无 Top-K/Top-P 截断 | 1 | 1.977 s | 1.974 s | 2.007 s | 64.7 token/s | 6160 MiB |
| temperature 1.0，无 Top-K/Top-P 截断 | 2 | 2.362 s | 2.323 s | 2.634 s | 108.4 token/s | 6644 MiB |
| temperature 0.6，Top-K 20 / Top-P 0.95 | 1 | 2.060 s | 2.059 s | 2.123 s | 62.1 token/s | 6435 MiB |
| temperature 0.6，Top-K 20 / Top-P 0.95 | 2 | 2.260 s | 2.257 s | 2.340 s | 113.3 token/s | 6410 MiB |

显存峰值是计时窗口内 `nvidia-smi` 每 500 ms 采样的整卡读数，包含其他 GPU 进程。采样配置按顺序运行，吞吐差异不足以单独归因于采样。输入采用合成 token，未测真实提示词下的全词表回退率。

## GPU trace

用 vLLM 内置的 PyTorch CUDA profiler，对开启 Top-K/Top-P 的 batch 1、2 各采集一批 32-token 生成。下表占比以 trace 中所有 GPU Kernel 的持续时间之和为分母。

| Batch | `_topk_topp_kernel` 调用次数 | 累计耗时 | 占比 | Marlin GEMM 占比 | FlashAttention split-KV 主核占比 |
|---|---:|---:|---:|---:|---:|
| 1 | 32 | 4.077 ms | 0.67% | 72.2% | 4.5% |
| 2 | 33 | 5.162 ms | 0.57% | 74.0% | 6.9% |

当前负载下，FlashAttention split-KV 的累计时间高于 Top-K/Top-P。不同上下文长度的收益需要单独测量。

## 实验文件

- [latency.json](latency.json) 保存逐次延迟数据、分位数及计时窗口。
- [gpu.csv](gpu.csv) 保存整卡显存和 GPU 利用率采样。
- [run.log](run.log) 保存离线推理实验的完整日志。
- [summary.txt](summary.txt) 保存延迟和 GPU Kernel 聚合统计。
- [Batch 1 trace](trace/sampled_b1_rank0.1796200921161206897.pt.trace.json.gz) 和 [Batch 2 trace](trace/sampled_b2_rank0.1796200922807109857.pt.trace.json.gz) 保存原始压缩 CUDA trace。

## 复跑

从本目录运行以下命令。依赖现有 vLLM 环境、本地模型缓存和足够的 GPU 显存。输出和编译缓存写入新建的临时目录。

```bash
(
  set -e
  experiment_dir=$(pwd)
  run_dir=$(mktemp -d /tmp/qwen3-awq-profile.XXXXXX)
  vllm_env=/root/.venvs/vllm
  export PATH="$vllm_env/bin:$PATH"
  export HF_HUB_OFFLINE=1
  export VLLM_CACHE_ROOT="$run_dir/vllm-cache"
  export TRITON_CACHE_DIR="$run_dir/triton-cache"
  export TORCHINDUCTOR_CACHE_DIR="$run_dir/inductor-cache"

  nvidia-smi --query-gpu=timestamp,memory.used,memory.free,utilization.gpu \
    --format=csv,nounits -lms 500 > "$run_dir/gpu.csv" &
  monitor_pid=$!
  trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT

  cd "$run_dir"
  uv run --no-project --python "$vllm_env/bin/python" "$vllm_env/bin/python" \
    "$experiment_dir/run.py" "$run_dir" > run.log 2>&1
  cp "$experiment_dir/summarize.py" "$run_dir/"
  uv run --no-project --python "$vllm_env/bin/python" "$vllm_env/bin/python" \
    summarize.py > summary.txt
  printf '%s\n' "$run_dir"
)
```

也可以直接在归档目录运行 [summarize.py](summarize.py)，从现有 JSON、CSV 与 trace 重新生成汇总。
