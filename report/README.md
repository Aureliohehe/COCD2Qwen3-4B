# vLLM 推理算子性能优化课程报告

报告题为《RTX 4060 上 Qwen3-4B-AWQ 的共享 INT8 词表加速与 KV Cache 容量权衡》。提交前在 [main.tex](main.tex) 填写姓名、学号、班级、指导教师和提交日期。

## 编译

需要 XeLaTeX、latexmk、BibTeX 及 TeX Live 的中文、图形和 `gbt7714` 支持。Debian/Ubuntu 可使用 `latexmk`、`texlive-xetex`、`texlive-lang-chinese`、`texlive-latex-extra`、`texlive-pictures`、`texlive-fonts-recommended` 和 `texlive-bibtex-extra`。

从仓库根目录执行。

```bash
make -C report
```

输出为 `report/build/main.pdf`。排版使用 A4 单栏、12 pt、2.5 cm 页边距、1.30 倍行距和 GB/T 7714 顺序编码。

## 数据与复现

- [第 3 章](chapters/03_profiling.tex)记录离线基线、输出投影归因、冷缓存带宽和候选筛选。
- [第 4 章](chapters/04_modeling.tex)给出逻辑权重流量、有效带宽支线和 Amdahl 估计。[第 5 章](chapters/05_implementation.tex)解释量化、加载和分派。
- [第 6 章](chapters/06_evaluation.tex)报告数值检查、算子计时、在线回放、固定显存边界与同容量对照。[数据附录](appendix/B_data.tex)索引原始数据。
- [复现附录](appendix/A_reproduction.tex)使用统一脚本 [reproduce-lm-head.sh](../experiments/reproduce-lm-head.sh)。从仓库根目录运行 `bash experiments/reproduce-lm-head.sh summary` 可在无需 GPU 的情况下重新生成归档汇总。

最终 FP16 对照的报告和演示表格共用[归档汇总](../experiments/2026-12-16-rtx4060-exact-shared-fp16-b512/results/summary.json)。更新归档汇总后，从仓库根目录重新生成 LaTeX 表格和 `slides.md` 中标记的表格，再构建 PDF 和 PPTX。

```bash
uv run --no-project --python 3.12 python report/render-final-comparison.py
make -C report deliverables
```

追加 `--check` 可检查两份表格而不写入文件。

## 评分项与材料

| 评分项 | 占比 | 报告及材料 |
| --- | ---: | --- |
| 优化效果 | 35% | 第 3–6 章的瓶颈、模型和性能证据 |
| 代码质量与可复现 | 30% | 第 5–7 章、测试与附录 A–C |
| 项目报告 | 25% | 全文、建模、实验与讨论 |
| 提交规范 | 10% | 第 7 章及附录 |
| 上游 PR 合并 | +10% | 额外加分项 |

定稿前核对封面个人信息、图表口径、数据链接和参考文献。

## 答辩演示

中文演示源文件为 [slides.md](slides.md)，第 10 页对应最终对照。安装 Pandoc 后即可构建 PowerPoint。

```bash
make -C report slides
```

使用 `make -C report deliverables` 同时生成 PDF 和 PPTX。两份文件默认写入 `report/build/`。可用 `BUILD_DIR=/tmp/qwen3-report` 指定输出目录。

## 公开版

在 Linux 上安装 Pandoc 和 jq 后，运行 `make -C report public-deliverables`。构建前会校验封面姓名和学号为空，并检查演示文稿的作者元数据。构建目录会另外生成 `SHA256SUMS`。

在 GitHub Actions 中可手动运行 **Build public course artifacts**，推送匹配 `course-evidence-*` 的新标签时也会触发。PDF、PPTX 与校验文件保存在该次运行的 `qwen3-public-course-artifacts` 产物中。

## 本次交付状态

最终混合流量对照与上游候选验证均已归档。在同 KV、同调度预算下，报告记录短请求收益与长请求尾延迟代价。上游 PR 按贡献门槛保留缺项，候选补丁、测试日志和逐题预测可从根目录实验索引核对。封面班级和实际提交日期留待填写。
