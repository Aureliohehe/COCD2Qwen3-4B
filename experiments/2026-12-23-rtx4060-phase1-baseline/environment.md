# 2026-12-23 Phase 1 实验环境

| 项目 | 实测 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU，SM 8.9，24 SM，32 MiB L2，NVIDIA-SMI 报告 8,188 MiB |
| NVIDIA 驱动 / CUDA | WSL NVIDIA-SMI 615.65.06，Windows KMD 616.56，CUDA UMD 13.4。PyTorch CUDA 运行构建为 13.2，未发现独立 `nvcc` |
| 主机 | Intel Core i7-14650HX，24 个逻辑 CPU，WSL 内存 7,824 MiB，Ubuntu 20.04.3 LTS，WSL2 kernel 6.6.87.2 |
| 软件 | Python 3.12.14，PyTorch 2.14.0+cu132，Triton 3.8.0，vLLM 0.34.0（wheel 构建 g62d4bc3c7） |
| 模型 | Qwen/Qwen3-4B-AWQ，固定快照 `74d4bd2bd4bff9cafc9345221320bffb08b406a3` |
| 模型配置 | Qwen3ForCausalLM，36 层，hidden 2560，32 Q 头、8 KV 头，head dim 128，词表 151936，输入嵌入与 LM head 绑权。AWQ 4 bit，组 128，启用 zero point，模型配置最大位置 40960 |
| 运行设置 | FP16 激活、单卡 TP/PP/DP=1、不使用 draft、禁用 prefix cache、启用 chunked prefill。上下文 4096，最多 12 条序列，每步 1024 token，KV 固定 1,434,451,968 字节，启动报告 9,728 token |
| 实际加载路径 | AutoAWQ Marlin、FlashAttention 2、LBNHC KV 布局，Torch Inductor 和 FULL_AND_PIECEWISE CUDA Graph；FlashInfer sampler 在本环境回退 |
| 测量工具 | vLLM HTTP streaming 与 Prometheus metrics、NVIDIA-SMI。PyTorch CUDA 可用，PATH 未发现 Nsight Systems 或 Nsight Compute |

实验从临时目录启动，使用虚拟环境中的 vLLM wheel。直接从源码根目录 import 会加载当前 checkout 并报告 `dev`，不等同于实测构建。源码导航基于 checkout `c98998bb4eaf8f9f6f5f056b9c5a2effe5a3eef2`，需在 Phase 2 用 wheel 或实际 trace 确认行号对应路径。系统日志报告 pinned host memory 不可用，UVA 使用 pageable host buffer 与显式 H2D 拷贝。基准前 WSL 无可见计算进程，但桌面 GPU 有显存占用与活动，整卡指标包含这部分。

模型卡及许可见固定快照。[Qwen3-4B-AWQ](https://huggingface.co/Qwen/Qwen3-4B-AWQ/tree/74d4bd2bd4bff9cafc9345221320bffb08b406a3)
