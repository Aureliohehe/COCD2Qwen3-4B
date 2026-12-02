# vLLM 推理算子性能优化课程报告

修改 [main.tex](main.tex) 开头的封面字段，从 [abstract.tex](abstract.tex)、[chapters/](chapters/) 和 [appendix/](appendix/) 填写正文。封面为课程项目样式。标题和章节适用于不同的目标算子，当前实验数据来自 RTX 4060 Laptop GPU 上的 Qwen3-4B-AWQ 初步基线。

## 编译

需要 XeLaTeX、latexmk、BibTeX 及 TeX Live 的中文、图形和 `gbt7714` 支持。Debian/Ubuntu 可使用 `latexmk`、`texlive-xetex`、`texlive-lang-chinese`、`texlive-latex-extra`、`texlive-pictures`、`texlive-fonts-recommended` 和 `texlive-bibtex-extra`。

从仓库根目录执行。

```bash
make -C report
```

也可在 `report/` 内执行 `latexmk -xelatex -outdir=build main.tex`。输出为 `report/build/main.pdf`。使用 `make -C report clean` 清理编译产物。

排版采用 A4 单栏、12 pt、2.5 cm 页边距和 1.30 倍行距。优先使用宋体、Times New Roman 和 Consolas。缺少这些字体时，依次回退到思源宋体或 Fandol 宋体、TeX Gyre Termes、JetBrains Mono 或 Latin Modern Mono。文献使用 GB/T 7714 顺序编码。

## 数据与图表

- [第 3 章](chapters/03_profiling.tex)使用[初步基线归档](../experiments/2026-12-02-rtx4060-qwen3-4b-awq/README.md)的实际吞吐和 trace 统计。vLLM 基线 Git Commit SHA、CPU、内存、操作系统和 CUDA Toolkit 版本留待补档。模型快照 SHA 与软件提交 SHA 应分别记录。
- [第 4 章](chapters/04_modeling.tex)包含 Roofline、Kernel 耗时与 Amdahl 模型。归一化 Roofline 图表示理论形状，计算上限、存储层级和测量点由正式实验确定。
- [插图目录](figures/README.md)列出了 Nsight 时间线、实测 Roofline、Kernel 对比和 Shape 热力图的替换文件名。`tables/` 以三线表保留实验环境、硬件性能计数器和端到端指标的填表位置。
- [第 7 章](chapters/07_contribution.tex)按 Issue、PR、CI 和 Review 记录工程进展，并链接附录中的复现指南、数据索引、代码链接和许可清单。

## 篇幅与评分对应

摘要约 1 页。第 1–8 章依次预留约 2、3、4、4、5、6、2、1 页，合计约 28 页。第 3–6 章约占这一规划的 68%。附录单独计。

| 评分项 | 占比 | 报告及材料 |
| --- | ---: | --- |
| 优化效果 | 35% | 第 3–6 章的瓶颈、模型和性能证据 |
| 代码质量与可复现 | 30% | 第 5–7 章、测试与附录 A–C |
| 项目报告 | 25% | 全文、建模、实验与讨论 |
| 提交规范 | 10% | 第 7 章及附录 |
| 上游 PR 合并 | +10% | 第 7 章对应的上游合并记录 |

定稿前搜索 `待填写`、`待补档`、`\todo` 和 `\pending`，替换占位内容，复核图表的实验口径和文献链接。
