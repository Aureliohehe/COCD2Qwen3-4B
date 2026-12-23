# RTX 4060 · Qwen3-4B-AWQ 混合流量的 prefill/decode 干扰

6 组无 profiler 配对中，较长伴随请求使短请求 ITL P95 全部上升。两条长输入 trace 中，22 个被完整捕获的 ≥50 ms 短请求输出间隔都与混合步 GPU 活动重合。该结果支持在 scheduler 侧验证短请求的 decode 干扰。

三个现成配置均未达到筛选门槛。仅在竞争步使用 384 token 总预算的实验原型，使短请求 ITL P95 配对中位数下降 30.8%，但长请求 TTFT P95 上升 21.5%，输出吞吐下降 4.3%。首次筛选未通过，原生 scheduler 仍是推荐基线。

- [Perf trace 与可复现归因报告](profiling_report.md)
- [候选筛选与权衡](results/phase2-candidates.md)
- [运行及重算命令](scripts/README.md)
- [原始回放、GPU 遥测和压缩 trace](raw/)
- [发现及下一轮假设](hypotheses.md)

归档使用 vLLM 0.34.0 构建 g62d4bc3c7，与此前 Phase 1 模型快照一致。代码通过提交钩子，scheduler 原型通过 3 项单元检查。独立确认轮用新种子验证性能权衡。

代码提交 SHA：2178a866960350eb41ff7574f006add6be5b0a1c。
