import ctypes
import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from statistics import median

import torch
from flashinfer.testing import bench_gpu_time_with_cupti
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    marlin_make_workspace_new,
)
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (
    awq_marlin_quantize,
)
from vllm.scalar_type import scalar_types


DEFAULT = (-1, -1, -1)
CANDIDATES = [(128, 128, 256), (64, 128, 128), (128, 64, 128)]


def load_shapes(root):
    result = Counter()
    batch = None
    for line in (root / "capture.log").read_text().splitlines():
        match = re.fullmatch(r"MARLIN_BATCH_BEGIN,(\d+)", line)
        if match:
            batch = int(match.group(1))
        elif line.startswith("MARLIN_BATCH_END,"):
            batch = None
        elif batch and line.startswith("MARLIN_SHAPE,"):
            m, k, n, bits, group, zp, tk, tn, threads, stages, sms = map(
                int, line.split(",")[1:]
            )
            if m == batch:
                result[m, k, n, bits, group, zp, tk, tn, threads, stages, sms] += 1
    assert {entry[0] for entry in result} == {1, 2}
    return result


def probe_launch(fn):
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA]
    ) as profile:
        fn()
        torch.cuda.synchronize()
    names = sorted({
        event.name for event in profile.events()
        if "marlin::Marlin<" in event.name
    })
    assert len(names) == 1, names
    args = names[0].split("marlin::Marlin<", 1)[1].split(">", 1)[0].split(",")
    threads, n_tiles, k_tiles = map(int, (args[4], args[6], args[7]))
    return (16 * k_tiles, 16 * n_tiles, threads), names[0]


def configure(hook, cfg):
    hook.marlin_probe_set(*cfg, 0)


def calibrate(hook, call, reference, out, cfg):
    configure(hook, cfg)
    call()
    torch.cuda.synchronize()
    assert hook.marlin_probe_calls() > 0
    if cfg != DEFAULT and not hook.marlin_probe_accepted():
        return None
    torch.testing.assert_close(out, reference, atol=0.012, rtol=0.02)
    launch, name = probe_launch(call)
    assert cfg == DEFAULT or cfg == launch, (cfg, launch)
    return {
        "requested": cfg,
        "actual": launch,
        "kernel": name,
        "max_abs_vs_dequantized_fp32": (out.float() - reference.float()).abs().max().item(),
        "rounds_us": [],
        "samples_us": [],
    }


@torch.inference_mode()
def main():
    root = Path(sys.argv[1])
    hook = ctypes.CDLL(str(root / "dispatch_probe.so"))
    hook.marlin_probe_set.argtypes = [ctypes.c_int] * 4
    hook.marlin_probe_accepted.restype = ctypes.c_int
    hook.marlin_probe_calls.restype = ctypes.c_long
    observed = load_shapes(root)
    dimensions = sorted({row[1:6] for row in observed})
    (root / "observed-shapes.json").write_text(
        json.dumps([{"m": row[0], "k": row[1], "n": row[2], "bits": row[3],
                     "group": row[4], "zero_point": bool(row[5]),
                     "selected_k_n_threads": list(row[6:9]), "stages": row[9],
                     "sms": row[10], "count": count}
                    for row, count in sorted(observed.items())], indent=2) + "\n"
    )
    device = torch.device("cuda:0")
    torch.manual_seed(0)
    rng = random.Random(0)
    results = []
    for k, n, bits, group, zp in dimensions:
        assert (bits, zp) == (4, 1)
        weight = torch.randn(k, n, dtype=torch.float16, device=device) / math.sqrt(k)
        w_ref, packed, scales, zeros = awq_marlin_quantize(weight, scalar_types.uint4, group)
        workspace = marlin_make_workspace_new(device)
        for m in (1, 2, 4, 8):
            x = torch.randn(m, k, dtype=torch.float16, device=device)
            out = torch.empty(m, n, dtype=torch.float16, device=device)
            reference = (x.float() @ w_ref.float()).half()
            def call():
                return ops.marlin_gemm(
                    x, out, packed, None, scales, None, zeros, workspace,
                    scalar_types.uint4, m, n, k, False, True, False,
                )

            baseline = calibrate(hook, call, reference, out, DEFAULT)
            options = [baseline]
            excluded = []
            default_output = out.clone()
            for cfg in CANDIDATES:
                if tuple(baseline["actual"]) == cfg:
                    continue
                candidate = calibrate(hook, call, reference, out, cfg)
                if candidate:
                    torch.testing.assert_close(out, default_output, atol=0.002, rtol=0.002)
                    options.append(candidate)
                else:
                    excluded.append(cfg)
            for _ in range(5):
                order = list(options)
                rng.shuffle(order)
                for option in order:
                    configure(hook, option["requested"])
                    samples = [
                        time * 1000 for time in bench_gpu_time_with_cupti(
                            call, dry_run_iters=10, repeat_iters=32,
                            use_cuda_graph=True, cold_l2_cache=True,
                        )
                    ]
                    option["rounds_us"].append(median(samples))
                    option["samples_us"].append(samples)
            for option in options:
                option["median_us"] = median(option["rounds_us"])
            result = {"m": m, "k": k, "n": n, "bits": bits, "group": group,
                      "options": options, "unsupported": excluded}
            results.append(result)
            (root / "results.json").write_text(json.dumps(results, indent=2) + "\n")
            print(
                f"RESULT M={m} K={k} N={n} "
                f"{[(option['actual'], round(option['median_us'], 3)) for option in options]}",
                flush=True,
            )


if __name__ == "__main__":
    main()
