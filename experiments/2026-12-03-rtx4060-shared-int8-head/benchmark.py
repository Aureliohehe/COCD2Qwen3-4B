import json
import random
import sys
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from flashinfer.testing import bench_gpu_time_with_cupti
from packed_head import PackedHead
from safetensors import safe_open
from safetensors.torch import load_file
from shared_head import GROUP, SharedHead


def samples(fn, repeat=12):
    return bench_gpu_time_with_cupti(
        fn,
        dry_run_iters=3,
        repeat_iters=repeat,
        use_cuda_graph=True,
        cold_l2_cache=True,
    )


def mib(tensors):
    return sum(x.numel() * x.element_size() for x in tensors) / 2**20


@torch.inference_mode()
def main():
    model, hidden_path, output = map(Path, sys.argv[1:])
    with safe_open(model / "model.safetensors", framework="pt") as handle:
        weight = handle.get_tensor("model.embed_tokens.weight").to(
            "cuda", torch.float16
        )
    shared = SharedHead(weight)
    marlin = PackedHead(weight, GROUP)
    hidden = load_file(hidden_path, device="cuda")
    torch.backends.cuda.matmul.allow_tf32 = False
    row_ids = torch.tensor([0, 1, 319, 7918, shared.n - 1], device="cuda")
    reference = (
        (
            shared.codes[row_ids].view(-1, shared.k // GROUP, GROUP).float()
            * shared.scales[row_ids, :, None].float()
        )
        .flatten(1)
        .half()
    )
    torch.testing.assert_close(shared.lookup(row_ids), reference, atol=0, rtol=0)

    result = {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "fp16_resident_mib": mib((weight,)),
        "separate_resident_mib": mib((weight, *marlin.buffers())),
        "shared_resident_mib": mib(shared.buffers()),
        "embedding_max_abs_error_vs_fp16": float(
            (reference - weight[row_ids]).abs().max()
        ),
        "embedding_cases": row_ids.numel(),
        "rows": {},
    }
    rng = random.Random(9)
    for m in (1, 2, 4, 8, 12):
        if m == 12:
            x = torch.cat((hidden["batch-8-group-0"][0], hidden["batch-4-group-0"][0]))
        else:
            x = hidden[f"batch-{m}-group-0"][0]
        torch.testing.assert_close(
            shared.project(x)[:, row_ids],
            (x.float() @ reference.float().T).half(),
            atol=0.015,
            rtol=0.002,
        )
        candidates = [(2, 4), (4, 4), (8, 4), (8, 8), (16, 8)]
        rng.shuffle(candidates)
        sweep = [
            (
                tile,
                warps,
                median(
                    samples(
                        lambda x=x, tile=tile, warps=warps: shared.project(
                            x, tile, warps
                        ),
                        6,
                    )
                ),
            )
            for tile, warps in candidates
        ]
        tile, warps, _ = min(sweep, key=lambda row: row[2])
        calls = {
            "fp16": lambda x=x: F.linear(x, weight),
            "marlin_int8": lambda x=x: marlin(x),
            "shared_int8": lambda x=x, tile=tile, warps=warps: shared.project(
                x, tile, warps
            ),
        }
        timings = {key: [] for key in calls}
        for _ in range(5):
            order = list(calls)
            rng.shuffle(order)
            for key in order:
                timings[key].append(samples(calls[key]))
        scores = [
            calls[key]().float() for key in ("fp16", "shared_int8", "marlin_int8")
        ]
        torch.testing.assert_close(scores[1], scores[2], atol=0.025, rtol=0.002)
        result["rows"][m] = {
            "tile": tile,
            "warps": warps,
            "sweep_ms": sweep,
            "samples_ms": timings,
            "median_ms": {
                key: median(map(median, val)) for key, val in timings.items()
            },
            "max_abs_difference_to_marlin": (scores[1] - scores[2]).abs().max().item(),
        }
        output.write_text(json.dumps(result, indent=2) + "\n")
        print(m, tile, warps, result["rows"][m]["median_ms"], flush=True)


if __name__ == "__main__":
    main()
