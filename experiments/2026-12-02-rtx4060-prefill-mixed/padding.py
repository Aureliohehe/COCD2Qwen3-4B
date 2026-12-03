import json
import math
import random
import sys
from pathlib import Path
from statistics import median

import torch
from flashinfer.testing import bench_gpu_time_with_cupti
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import marlin_make_workspace_new
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import awq_marlin_quantize
from vllm.scalar_type import scalar_types


@torch.inference_mode()
def main():
    out = Path(sys.argv[1])
    torch.manual_seed(0)
    rng = random.Random(0)
    device = torch.device("cuda:0")
    results = []
    for k, n in ((2560, 6144), (2560, 19456), (4096, 2560), (9728, 2560)):
        weight = torch.randn(k, n, dtype=torch.float16, device=device) / math.sqrt(k)
        ref_weight, packed, scales, zeros = awq_marlin_quantize(weight, scalar_types.uint4, 128)
        for m in (65, 129):
            padded = math.ceil(m / 64) * 64
            x = torch.randn(m, k, dtype=torch.float16, device=device)
            xpad = torch.zeros(padded, k, dtype=torch.float16, device=device)
            xpad[:m].copy_(x)
            base_out = torch.empty(m, n, dtype=torch.float16, device=device)
            pad_out = torch.empty(padded, n, dtype=torch.float16, device=device)
            locks = marlin_make_workspace_new(device)

            def launch(a, c):
                return ops.marlin_gemm(
                    a, c, packed, None, scales, None, zeros, locks, scalar_types.uint4,
                    a.shape[0], n, k, False, True, False,
                )

            def baseline():
                return launch(x, base_out)

            def pre_padded():
                return launch(xpad, pad_out)[:m]

            def padded_with_copy():
                xpad[:m].copy_(x)
                return pre_padded()

            ref = (x.float() @ ref_weight.float()).half()
            a = baseline()
            b = padded_with_copy()
            torch.testing.assert_close(a, ref, atol=0.012, rtol=0.02)
            torch.testing.assert_close(b, a, atol=0.002, rtol=0.002)
            print("MAX_ABS", m, k, n, (a.float() - ref.float()).abs().max().item(), (b.float() - a.float()).abs().max().item(), flush=True)
            options = {
                "default": baseline,
                "pre_padded": pre_padded,
                "padded_with_copy": padded_with_copy,
            }
            rows = {name: [] for name in options}
            for _ in range(5):
                order = list(options)
                rng.shuffle(order)
                for name in order:
                    elapsed_ms = bench_gpu_time_with_cupti(
                        options[name], dry_run_iters=5, repeat_iters=20,
                        use_cuda_graph=True, cold_l2_cache=True,
                    )
                    rows[name].append([sample * 1000 for sample in elapsed_ms])
            medians = {name: median([median(samples) for samples in rounds]) for name, rounds in rows.items()}
            results.append({"m": m, "padded_m": padded, "k": k, "n": n, "samples_us": rows, "median_us": medians})
            print("PADDING", m, k, n, medians, flush=True)
    (out / "padding.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
