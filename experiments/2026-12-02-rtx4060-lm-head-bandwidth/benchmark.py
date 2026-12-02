import json
import os
import random
import sys
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from flashinfer.testing import bench_gpu_time_with_cupti
from safetensors import safe_open
from vllm.triton_utils import tl, triton


@triton.jit
def read_weight_words(words, checksum, size, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    values = tl.load(words + offsets, offsets < size, other=0)
    tl.store(checksum + pid, tl.sum(values, axis=0))


def timed(call, repeats):
    if os.environ.get("BENCH_TIMER") == "kineto":
        return timed_kineto(call, repeats)
    samples = bench_gpu_time_with_cupti(
        call, dry_run_iters=3, repeat_iters=repeats,
        use_cuda_graph=True, cold_l2_cache=True,
    )
    return [sample * 1000 for sample in samples]


def timed_kineto(call, repeats):
    # Split the flush and operation into distinct CUDA graph nodes.
    flush = torch.empty(64 * 1024 * 1024, device="cuda", dtype=torch.uint8)
    for _ in range(3):
        flush.zero_()
        call()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        flush.zero_()
        call()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
    ) as profile:
        for _ in range(repeats):
            graph.replay()
        torch.cuda.synchronize()
    samples = [
        event.device_time_total for event in profile.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
        and any(name in event.name for name in ("gemvx::", "cutlass::", "read_weight_words"))
    ]
    assert len(samples) == repeats, (len(samples), repeats)
    return samples


def kernel_names(call):
    call()
    torch.cuda.synchronize()
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CUDA],
    ) as profiler:
        call()
        torch.cuda.synchronize()
    return sorted({
        event.name for event in profiler.events()
        if event.device_type == torch.autograd.DeviceType.CUDA
    })


@torch.inference_mode()
def main():
    out, model = map(Path, sys.argv[1:3])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    actual = [
        json.loads((out / f"batch-{many}.observed.json").read_text())
        for many in (1, 2)
    ]
    assert all(len(cases) == 1 for cases in actual)
    for batch, (record,) in enumerate(actual, start=1):
        assert record["input_shape"] == [batch, 2560]
        assert record["weight_shape"] == [151936, 2560]
        assert record["input_dtype"] == record["weight_dtype"] == "torch.float16"

    with safe_open(model / "model.safetensors", framework="pt", device="cpu") as handle:
        cpu_weight = handle.get_tensor("model.embed_tokens.weight")
        weight = cpu_weight.to("cuda", torch.float16).contiguous()
    del cpu_weight
    torch.manual_seed(seed)
    batches = {m: torch.rand(m, weight.shape[1], device="cuda", dtype=weight.dtype) for m in (1, 2)}
    words = weight.view(torch.int32).flatten()
    rng = random.Random(seed)
    tuning = []
    configs = [(block, warps) for block in (4096, 8192, 16384, 32768) for warps in (4, 8)]
    rng.shuffle(configs)
    checksums = {}
    for block, warps in configs:
        checksum = torch.empty(triton.cdiv(words.numel(), block), device="cuda", dtype=torch.int64)
        read_weight_words[(checksum.numel(),)](
            words, checksum, words.numel(), BLOCK=block, num_warps=warps,
        )
        checksums[block, warps] = checksum

    for block, warps in configs:
        checksum = checksums[block, warps]
        def read():
            read_weight_words[(checksum.numel(),)](
                words, checksum, words.numel(), BLOCK=block, num_warps=warps,
            )
        samples = timed(read, 8)
        tuning.append({"block": block, "warps": warps, "median_us": median(samples), "samples_us": samples})

    best = min(tuning, key=lambda case: case["median_us"])
    block, warps = best["block"], best["warps"]
    checksum = checksums[block, warps]

    def read():
        read_weight_words[(checksum.numel(),)](
            words, checksum, words.numel(), BLOCK=block, num_warps=warps,
        )

    def project(batch):
        return F.linear(batches[batch], weight)

    weight_bytes = weight.numel() * weight.element_size()
    entries = {"read": {"kernel_names": kernel_names(read), "samples_us": []}}
    for m in batches:
        scores = project(m)
        subset = weight[::173][:512].float()
        expected = (batches[m].float() @ subset.T).half()
        torch.testing.assert_close(scores[:, ::173][:, :512], expected, atol=0.01, rtol=0.01)
        entries[str(m)] = {"kernel_names": kernel_names(lambda: project(m)), "samples_us": []}

    calls = {"read": read, **{str(m): (lambda m=m: project(m)) for m in batches}}
    if seed != 0:
        for _ in range(12):
            for call in calls.values():
                call()
        torch.cuda.synchronize()
    for round_number in range(1, 6):
        order = list(calls)
        rng.shuffle(order)
        for name in order:
            samples = timed(calls[name], 12)
            entries[name]["samples_us"].append(samples)
        print(
            "ROUND", round_number,
            {name: round(median(data["samples_us"][-1]), 2) for name, data in entries.items()},
            flush=True,
        )

    for entry in entries.values():
        entry["medians_us"] = [median(samples) for samples in entry["samples_us"]]
        entry["median_us"] = median(entry["medians_us"])
        entry["weight_bytes_per_second"] = weight_bytes * 1e6 / entry["median_us"]
    result = {
        "seed": seed,
        "timer": os.environ.get("BENCH_TIMER", "flashinfer_cupti"),
        "model_weight": "model.embed_tokens.weight",
        "shape": list(weight.shape),
        "dtype": str(weight.dtype),
        "weight_bytes": weight_bytes,
        "read_tuning": tuning,
        "read_config": [block, warps],
        "measurements": entries,
    }
    (out / "bandwidth.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
