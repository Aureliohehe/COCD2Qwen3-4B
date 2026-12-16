# RTX 4060 上游 online INT8 group-128 候选验证

候选实现基于 vLLM 上游 `8bbca5e11191454609db31314878ebbd1bf6c61f`，复用在线量化、绑权副本与 Marlin kernel，增加 `int8_per_group_128` 的显式 LM head 配方。GitHub 开放 PR 查询覆盖 `int8_per_group_128`、`W8A16 lm_head`、`OnlineLMHeadMethodBase int8`，均未找到等价候选。已有 #63402 的 group-32 路径实际能在本次 CUDA GPU 上运行，因此加入正面比较。

**上游提交结论：缺项。** group-128 相对 FP16 的小批量 decode 更快，已有 group-32 在同样条件下也具备该优势。group-128 相对 group-32 的配对差值小、方向随轮次变化，省下的 scale 存储没有增加实测 KV 容量。项目负责人确认本轮课程交付采用此结果，并披露 PR 缺项。

## 基准

同一 RTX 4060 Laptop GPU、同一 Qwen/Qwen3-4B-AWQ `74d4bd2bd4bff9cafc9345221320bffb08b406a3` 快照、FP16 激活。三个配置各独立启动三次，交错启动。表中后两列分别为每个配对内计算的相对延迟变化再取中位数。负值表示更快。

| Forward 场景 | group-128 相对 FP16 | group-128 相对 group-32 |
| --- | ---: | ---: |
| Decode 1 | −13.71% | +0.22% |
| Decode 8 | −9.97% | +0.32% |
| Prefill 512 | −0.61% | +0.21% |

实测权重加载占用约为 FP16 2.50 GiB、group-32 2.89 GiB、group-128 2.87 GiB。对应 KV 容量为 12,288、9,728、9,728 token。Forward 样本有时钟和温度波动，三个配对可核查，当前证据支持相对已有方案做出保守决定。 [逐轮结果与日志](data/forward/)

## 模型质量

固定 ARC-Challenge test 修订 `210d026faf9955653af8916fad021475a3f00453`。按原始选项顺序约束输出为 A/B/C/D，贪心生成一个 token。全部 1,165 道可用四选一题参与评测。FP16 与 group-128 均为 986/1,165（84.64%），逐题选择完全一致。该结果仅覆盖此次模型、任务及解码设置。

[原版预测](data/arc-base.json) · [候选预测](data/arc-candidate.json) · [检查点来源](https://huggingface.co/Qwen/Qwen3-4B-AWQ/tree/74d4bd2bd4bff9cafc9345221320bffb08b406a3)

## 复现

在基线提交检出两个工作树，在候选树应用 [候选补丁](candidate.patch)，使用与基线匹配的预编译扩展和可用的 CUDA 依赖。下面命令在本目录运行，替换本地路径。ARC 文件可用已归档的 `prepare-arc.sh` 下载，评测脚本会检查 SHA-256。

```bash
bash bench_forward.sh "$base_tree" "$candidate_tree" "$model_snapshot" "$output_dir"
cd "$base_tree"
uv run --no-project --python "$candidate_tree/.venv/bin/python" \
  "$candidate_tree/.venv/bin/python" "$evidence/evaluate_arc.py" \
  "$model_snapshot" "$arc_parquet" "$base_json"
cd "$candidate_tree"
uv run --no-project --python .venv/bin/python .venv/bin/python \
  "$evidence/evaluate_arc.py" "$model_snapshot" "$arc_parquet" "$candidate_json" \
  --int8-head
```

使用 `Qwen/Qwen3-0.6B` 官方快照 `c1899de289a04d12100db370d81485cdf75e47ca` 验证真实入口。基线运行 `.venv/bin/python -m pytest -q tests/models/quantization/test_online_int8_lm_head.py`，因缺少配方得到 `1 failed in 0.33s`。候选运行 `.venv/bin/python -m pytest -q tests/quantization/test_online_lm_head.py tests/models/quantization/test_online_int8_lm_head.py`，得到 `68 passed, 8 warnings in 46.63s`。真实入口检查实际 LM head 方法与生成 logprobs。此代码和验证使用了 AI 辅助，补丁与试验数据本地归档。

[基线失败日志](data/base-model-pytest.log) · [候选测试日志](data/candidate-model-pytest.log)

`pr-checklist` 审查确认候选只扩展现有 online 量化配置，覆盖真实加载路径，用户文档与 Buildkite 路径检查通过。Ruff、Markdown 和类型检查通过。全局未使用代码检查在候选和未修改基线上均报告相同 8 项诊断。候选未进入公开 PR，暂无上游 CI 或 review。 [候选检查日志](data/precommit-final.log) · [同基线检查日志](data/base-dead-code.log)
