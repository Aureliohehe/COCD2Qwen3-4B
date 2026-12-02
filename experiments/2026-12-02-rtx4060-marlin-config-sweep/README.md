# RTX 4060 上的 Marlin 小批次配置扫描

**结论。** 对 Qwen3-4B-AWQ 实际 decode 中的四组 K/N，当前默认配置在 `M=1、2、4、8` 的全部 16 个形状上均取得最低延迟中位数。已有候选里没有找到值得修改的配置选择。

## 工作负载与方法

- GPU 为 RTX 4060 Laptop（SM89，24 SM）。使用独立部署环境 vLLM 0.34.0、PyTorch 2.14.0+cu132 和 Triton 3.8.0。形状来自本地 Qwen3-4B-AWQ 快照 `74d4bd2bd4bff9cafc9345221320bffb08b406a3` 的真实权重推理。
- 在 `LLM.generate` 中以 eager 模式记录两个真实 decode batch 的 Marlin 调用。只统计实际 `M` 等于 batch 的调用，过滤 512-token prefill。四组 K/N 在每个 batch 各出现 144 次。权重量化为 INT4，group size 128，启用 zero point，FP16 激活。
- 复用仓库 Marlin benchmark 的 AWQ 权重生成函数，用相同形状的随机输入和量化权重隔离单个算子。在安装包现有的主机配置选择函数上使用临时诊断 shim，调用原二进制的配置约束和已编译模板选择，只放行合法候选。每个候选都通过 CUDA profiler 核对实际发射的 Kernel 模板。工作区源代码快照为 `c98998bb4e`，实验执行的是部署包中的 GPU Kernel。
- 主结果使用 FlashInfer CUPTI 计时、CUDA Graph 和每次计时前清空 L2。每个形状交替测 5 轮，每轮预热 10 次并采集 32 个样本，取轮次中位数的中位数。三组参数按 `thread_k / thread_n / threads` 表示。
- 首轮缺少 Python CUPTI 绑定，FlashInfer 回退到 CUDA Graph events。该轮的张量被闭包捕获，回退路径没有可用于轮换的显式张量参数，因此将该数据保留为不强制清空 L2 的补充对照。主结果的 `cupti-python==13.2.0` 安装在临时目录，部署环境的包保持原版本。
- 全部 48 个形状与配置组合都通过对同一反量化权重 FP32 矩阵乘参考的输出检查，最大绝对误差为 0.001953125。两种候选还与同形状的默认输出直接比较并通过容差检查。

## 真实 decode 形状结果

下表给出实际采到的 `M=1、2`。时间单位为 µs，最快配置均为默认的 `128/128/256`。「候选慢」是最快非默认候选相对默认配置的逐轮差值中位数。

| M | K | N | 默认耗时 | 最快非默认配置 | 非默认耗时 | 候选慢 |
|---:|---:|---:|---:|---|---:|---:|
| 1 | 2560 | 6144 | 50.899 | 64/128/128 | 51.404 | 1.00% |
| 2 | 2560 | 6144 | 49.779 | 64/128/128 | 50.503 | 1.62% |
| 1 | 2560 | 19456 | 149.251 | 64/128/128 | 151.520 | 1.58% |
| 2 | 2560 | 19456 | 149.361 | 64/128/128 | 151.746 | 1.68% |
| 1 | 4096 | 2560 | 35.398 | 64/128/128 | 36.270 | 2.63% |
| 2 | 4096 | 2560 | 35.437 | 64/128/128 | 36.192 | 2.18% |
| 1 | 9728 | 2560 | 77.138 | 128/64/128 | 78.706 | 1.94% |
| 2 | 9728 | 2560 | 77.385 | 128/64/128 | 78.930 | 2.09% |

包含 `M=4、8` 的 16 个形状中，最快非默认候选的配对中位数慢 0.52%–2.80%，偶有单轮反转。CUDA event 对照也选出同一个默认配置。结论覆盖当前小批次候选列表和这四组 K/N；其他 M 值、量化格式以及新配置需要单独测量。

## 原始资料与复跑

- [实际形状](observed-shapes.json) · [形状采集日志](capture.log)
- [CUPTI 汇总](summary.csv) · [CUPTI 原始样本](results.json) · [运行日志](benchmark.log) · [GPU 采样](gpu.csv)
- [CUDA event 对照](event-fallback/summary.csv)

从本目录运行。脚本默认使用 `/root/.venvs/vllm`、`/root/infra/vllm-qwen3-4B-AWQ` 和同一模型快照，可分别通过 `VLLM_BENCH_ENV`、`VLLM_SOURCE` 和 `VLLM_BENCH_MODEL` 覆盖。诊断库和输出写入临时目录。

```bash
out=$(mktemp -d /tmp/qwen3-marlin-sm89.XXXXXX)
cp dispatch_probe.cpp capture_shapes.py benchmark.py summarize.py "$out/"
bash setup.sh "$out"
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
site=$(find "$venv/lib" -maxdepth 2 -name site-packages -print -quit)
uv pip install --python "$venv/bin/python" --target "$out/cupti-bindings" \
  --no-deps cupti-python==13.2.0
PYTHONPATH="$out/cupti-bindings${PYTHONPATH:+:$PYTHONPATH}" \
LD_LIBRARY_PATH="$site/nvidia/cu13/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
  bash run_benchmark.sh "$out"
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
  "$out/summarize.py" "$out/results.json" > "$out/summary.csv"
```
