import json
import sys
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from flashinfer.testing import bench_gpu_time_with_cupti
from safetensors import safe_open

from exact_lookup import ExactEmbeddingHead
from packed_lookup import SharedPackedHead


@torch.inference_mode()
def main():
    model, output = map(Path, sys.argv[1:])
    with safe_open(model / "model.safetensors", framework="pt") as handle:
        checkpoint = handle.get_tensor("model.embed_tokens.weight").cuda()
    fp16 = checkpoint.half()
    exact = ExactEmbeddingHead(checkpoint)
    shared = SharedPackedHead(fp16)
    del checkpoint
    for start in range(0, exact.n, 1024):
        stop = min(start + 1024, exact.n)
        ids = torch.arange(start, stop, device="cuda")
        actual = exact.lookup(ids).view(torch.int16)
        expected = fp16[start:stop].view(torch.int16)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    for name in ("weight", "scales"):
        assert torch.equal(getattr(exact, name), getattr(shared, name))
    result = {
        "exact_fp16_rows": exact.n,
        "exact_fp16_values": exact.n * exact.k,
        "exceptions": exact.exceptions.numel(),
        "resident_mib": sum(x.numel() * x.element_size() for x in exact.buffers())
        / 2**20,
        "lookup_median_us": {},
    }
    torch.manual_seed(6)
    for size in (1, 12, 128, 1024):
        tokens = torch.randint(0, exact.n, (size + 1,), device="cuda")[1:]
        calls = {
            "fp16": lambda tokens=tokens: F.embedding(tokens, fp16),
            "shared_quantized": lambda tokens=tokens: shared.lookup(tokens),
            "shared_exact": lambda tokens=tokens: exact.lookup(tokens),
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
