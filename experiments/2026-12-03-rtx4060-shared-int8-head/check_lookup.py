import json
import sys
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from flashinfer.testing import bench_gpu_time_with_cupti
from packed_lookup import SharedPackedHead
from safetensors import safe_open
from shared_head import GROUP, SharedHead


@torch.inference_mode()
def main():
    model, output = map(Path, sys.argv[1:])
    with safe_open(model / "model.safetensors", framework="pt") as handle:
        weight = handle.get_tensor("model.embed_tokens.weight").to(
            "cuda", torch.float16
        )
    packed = SharedPackedHead(weight)
    row_major = SharedHead(weight)
    torch.manual_seed(4)
    ids = torch.cat(
        (
            torch.arange(128, device="cuda"),
            torch.randint(0, packed.n, (4096,), device="cuda"),
            torch.arange(packed.n - 128, packed.n, device="cuda"),
        )
    )
    expected = (
        (
            row_major.codes[ids].reshape(-1, packed.k // GROUP, GROUP).float()
            * row_major.scales[ids, :, None].float()
        )
        .flatten(1)
        .half()
    )
    actual = packed.lookup(ids)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(packed.lookup(ids[1:17]), expected[1:17], atol=0, rtol=0)
    result = {
        "exact_lookup_rows": len(ids),
        "shared_mib": sum(t.numel() * t.element_size() for t in packed.buffers())
        / 2**20,
        "max_abs_error_against_fp16_embedding": float(
            (expected - weight[ids]).abs().max()
        ),
        "lookup_median_us": {},
    }
    for size in (1, 12, 128, 1024):
        tokens = ids[:size].contiguous()
        calls = {
            "fp16": lambda tokens=tokens: F.embedding(tokens, weight),
            "shared_marlin": lambda tokens=tokens: packed.lookup(tokens),
        }
        rounds = {name: [] for name in calls}
        for index in range(5):
            order = tuple(calls) if index % 2 == 0 else tuple(reversed(calls))
            for name in order:
                rounds[name].append(
                    1000
                    * median(
                        bench_gpu_time_with_cupti(
                            calls[name],
                            dry_run_iters=3,
                            repeat_iters=24,
                            cold_l2_cache=True,
                            use_cuda_graph=True,
                        )
                    )
                )
        result["lookup_median_us"][size] = {
            key: median(value) for key, value in rounds.items()
        }
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
