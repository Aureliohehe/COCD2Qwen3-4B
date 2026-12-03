import argparse
import json
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from benchmark import quality
from flashinfer.testing import bench_gpu_time_with_cupti
from packed_head import PackedHead
from safetensors import safe_open
from safetensors.torch import load_file


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("hidden", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    with safe_open(args.model / "model.safetensors", framework="pt") as handle:
        weight = handle.get_tensor("model.embed_tokens.weight").to(
            "cuda", torch.float16
        )
    packed = PackedHead(weight, 128)
    captured = load_file(args.hidden, device="cuda")
    result = {}
    for m in (8, 9, 12):
        xs = torch.cat(
            [captured["batch-8-group-0"], captured["batch-4-group-1"]], dim=1
        )[:, :m].contiguous()
        x = xs[0]
        errors = quality(weight, packed, xs, 128)
        calls = {"fp16": lambda x=x: F.linear(x, weight), "int8": lambda x=x: packed(x)}
        samples = {name: [] for name in calls}
        for round_number in range(5):
            order = ("fp16", "int8") if round_number % 2 == 0 else ("int8", "fp16")
            for name in order:
                samples[name].append(
                    bench_gpu_time_with_cupti(
                        calls[name],
                        dry_run_iters=4,
                        repeat_iters=16,
                        use_cuda_graph=True,
                        cold_l2_cache=True,
                    )
                )
        result[m] = {
            "quality": errors,
            "samples_ms": samples,
            "median_ms": {
                key: median(map(median, rounds)) for key, rounds in samples.items()
            },
        }
        args.output.write_text(json.dumps(result, indent=2) + "\n")
        print(m, result[m]["median_ms"], flush=True)


if __name__ == "__main__":
    main()
