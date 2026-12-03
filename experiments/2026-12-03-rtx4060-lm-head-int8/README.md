# Qwen3-4B-AWQ 的 INT8 LM head

在 RTX 4060 Laptop GPU（8 GiB，SM89，驱动 616.56）上评估只量化输出投影的原型。使用模型快照 `74d4bd2bd4bff9cafc9345221320bffb08b406a3`、vLLM 0.34.0、PyTorch 2.14.0+cu132、FlashAttention 2 和 CUPTI 13.2.0。主模型的 AWQ 权重与输入 embedding 使用原有路径。vLLM 源码工作区为 `c98998bb4e`，运行的是部署包。

## 算子级结果

用原模型在成对固定短请求上采集 batch 1、2、4、8 的实际 FP16 decode hidden states，排除 prefill 投影。每档有两个 prompt 组、各 23 个 decode 步，共 690 个 token 位置。FP16 基线复用已有 `F.linear` 路径，对称 INT8 候选使用同一 checkpoint 中的绑定权重，分别按输出通道和按 K 每 128 行缩放，用现有 Marlin W8A16 内核。量化和打包在启动时进行。每个形状用冷 L2 的 CUDA Graph CUPTI 回放计时 5 轮，每轮随机调整路径顺序，每组采集 16 个样本。

| Batch | FP16 中位数（ms） | INT8 逐通道（ms） | INT8 组 128（ms） | 组 128 延迟降幅 | 组 128 top-1 一致 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4.641 | 2.280 | 2.056 | 55.7% | 46/46 |
| 2 | 5.351 | 1.963 | 1.868 | 65.1% | 92/92 |
| 4 | 5.018 | 1.995 | 2.016 | 59.8% | 183/184 |
| 8 | 4.659 | 1.987 | 2.050 | 56.0% | 366/368 |

两种 INT8 路径均通过抽样 logits 与独立反量化 FP32 参考的比较（`atol=0.025, rtol=0.002`）。表中的 top-1 以原始 FP16 投影为比较对象。其 top-1 在量化后都仍位于 top-5 内（690/690）。组 128 的全词表平均绝对 logit 差为 0.0155–0.0169，逐通道为 0.0193–0.0208。组 128 在 batch 1、2 的五轮配对中分别减少 46.8%–61.4%、56.8%–68.1% 延迟，超过 25% 接入门槛。

逐通道权重加 scale 为 371.2 MiB，组 128 为 376.7 MiB。模型继续保留共享的 741.9 MiB FP16 embedding。组 128 单次 eager 调用的峰值动态显存比 FP16 多约 0.38 MiB。选择组 128 进入模型级对照，因为它在目标 batch 的实测延迟更低，且各档的平均绝对 logit 差较小。 [算子原始样本](kernel/results.json) · [采集日志](capture/run.log)

## 模型级对照

实验脚本在模型加载后构建 INT8 输出副本，保留原有的共享 FP16 权重。一次投影的行数至多为 8 且无额外 bias 时调用 INT8，其余形状走 FP16。两组使用相同的 GPU 内存预算（0.64）、最大上下文（1024）、最大并发（8）、混合预填充预算（1024），保留 torch.compile 和 CUDA Graph，关闭前缀缓存。各进程预热后，按随机顺序测试 batch 1、2、8，每组 6 次，每请求固定生成 48 token。时间从请求入队前开始，通过本地引擎逐 token 接收输出。

用固定的 ARC-Challenge test 四选一子集补充质量检查。固定数据修订版本，种子 0 采样 128 题，重标为 A–D 选项，限制模型输出一个选项 token。两条路径使用同一题序、输入与采样配置。 [数据集](https://huggingface.co/datasets/allenai/ai2_arc/tree/210d026faf9955653af8916fad021475a3f00453/ARC-Challenge)

第一组先测 INT8，第二组先测 FP16。两组均观察到逐 token 延迟中位数下降及输出吞吐提升。

| Batch | 第 1 组逐 token 延迟（ms，FP16 → INT8） | 第 2 组逐 token 延迟（ms，FP16 → INT8） | 两组输出吞吐增幅 | 两组首 token 延迟中位数降幅 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 18.93 → 16.55（12.6%） | 18.99 → 16.89（11.0%） | 15.0%–17.2% | 6.4%–13.8% |
| 2 | 18.86 → 16.64（11.8%） | 19.00 → 16.94（10.8%） | 14.5%–16.7% | 11.6%–15.9% |
| 8 | 19.44 → 17.07（12.2%） | 19.50 → 17.40（10.8%） | 14.0%–15.1% | 3.8%–6.3% |

相同显存预算下，第 1 组 KV 容量从 12,288 降到 9,728 token，第 2 组从 14,848 降到 12,288 token，两次均减少 2,560 token。第 1 组两组别首次编译，第 2 组复用编译缓存，启动时记录的临时激活预算也相应不同。四次模型测量的 ARC 子集准确率均为 109/128（85.2%），选项逐题一致。该质量结果覆盖本次四选一小样本。 [模型汇总、原始样本和启动日志](model/summary.json)

当前原型在短请求的固定批量下实现了稳定加速，代价是单卡的 KV 容量。可作为课程项目的可复现优化结果，部署收益取决于上下文长度与并发压力。

## 复跑

从本目录执行。默认使用 `/root/.venvs/vllm` 和本地权重，可通过 `VLLM_BENCH_ENV`、`VLLM_BENCH_MODEL` 覆盖。

```bash
out=$(mktemp -d /tmp/qwen3-head-int8.XXXXXX)
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
uv pip install --python "$venv/bin/python" --target "$out/cupti-bindings" \
  --no-deps cupti-python==13.2.0
bash run.sh "$out"
bash prepare-arc.sh "$out"
bash run-model.sh "$out/model/pair1-int8" int8 --arc "$out/arc-sample.json"
bash run-model.sh "$out/model/pair1-fp16" fp16 --arc "$out/arc-sample.json"
bash run-model.sh "$out/model/pair2-fp16" fp16 --arc "$out/arc-sample.json" --seed 1
bash run-model.sh "$out/model/pair2-int8" int8 --arc "$out/arc-sample.json" --seed 1
uv run --no-project --python "$venv/bin/python" "$venv/bin/python" \
  summarize.py "$out"/model/pair* > "$out/model/summary.json"
```
