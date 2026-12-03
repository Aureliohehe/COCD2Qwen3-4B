import argparse
import json
import random
from importlib.metadata import version
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F
from cupti import cupti
from flashinfer.testing import bench_gpu_time_with_cupti
from packed_head import PackedHead
from safetensors import safe_open
from safetensors.torch import load_file


def mib(tensors):
    return sum(tensor.numel() * tensor.element_size() for tensor in tensors) / 2**20


def quality(weight, head, xs, group_size):
    group = weight.shape[1] if group_size == -1 else group_size
    # Independently reconstruct a small subset of quantized rows in FP32.
    cols = torch.arange(0, weight.shape[0], 297, device=weight.device)[:512]
    rows = weight[cols].float().reshape(cols.numel(), -1, group)
    scale = (
        (rows.abs().amax(dim=-1, keepdim=True) / 127).clamp_min(2**-24).half().float()
    )
    reference = ((rows / scale).round().clamp(-127, 127) * scale).flatten(1)
    top1, top5, errors, nll_deltas = [], [], [], []
    for x in xs:
        full = F.linear(x, weight).float()
        candidate = head(x).float()
        expected = x.float() @ reference.T
        torch.testing.assert_close(candidate[:, cols], expected, atol=0.025, rtol=0.002)
        ids = full.argmax(dim=-1, keepdim=True)
        candidate_ids = candidate.topk(5).indices
        top1.append(candidate_ids[:, 0] == ids[:, 0])
        top5.append((candidate_ids == ids).any(dim=-1))
        errors.append((candidate - full).abs())
        nll_deltas.append(
            full.log_softmax(dim=-1).gather(1, ids)
            - candidate.log_softmax(dim=-1).gather(1, ids)
        )
    diff = torch.cat(errors)
    return {
        "tokens": diff.shape[0],
        "top1_matches": torch.cat(top1).sum().item(),
        "fp16_top1_in_int8_top5": torch.cat(top5).sum().item(),
        "mean_abs_logit_error": diff.mean().item(),
        "max_abs_logit_error": diff.max().item(),
        "mean_fp16_top1_nll_delta": torch.cat(nll_deltas).mean().item(),
    }


def peak_mib(fn):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    _output = fn()
    torch.cuda.synchronize()
    return (torch.cuda.max_memory_allocated() - baseline) / 2**20


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("hidden", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    assert cupti is not None
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = random.Random(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    with safe_open(args.model / "model.safetensors", framework="pt") as source:
        weight = source.get_tensor("model.embed_tokens.weight").to(
            "cuda", torch.float16
        )
    heads = {
        name: PackedHead(weight, group)
        for name, group in (
            ("int8_channel", -1),
            ("int8_g128", 128),
        )
    }
    result = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "vllm": version("vllm"),
        "cupti_python": version("cupti-python"),
        "flashinfer": version("flashinfer-python"),
        "model_snapshot": args.model.name,
        "seed": args.seed,
        "batches": {},
        "resident_mib": {
            "fp16": mib((weight,)),
            **{name: mib(head.buffers()) for name, head in heads.items()},
        },
    }
    hidden = load_file(args.hidden, device="cuda")
    for batch in (1, 2, 4, 8):
        xs = torch.cat([hidden[f"batch-{batch}-group-{i}"] for i in range(2)])
        x = xs[0]
        calls = {"fp16": lambda x=x: F.linear(x, weight)}
        calls.update(
            {name: (lambda x=x, head=head: head(x)) for name, head in heads.items()}
        )
        checks = {
            name: quality(weight, head, xs, group)
            for (name, head), group in zip(heads.items(), (-1, 128), strict=True)
        }
        data = {
            name: {"peak_temporary_mib": peak_mib(fn), "samples_ms": []}
            for name, fn in calls.items()
        }
        for _ in range(12):
            for fn in calls.values():
                fn()
        for _ in range(5):
            order = list(calls)
            rng.shuffle(order)
            for name in order:
                data[name]["samples_ms"].append(
                    bench_gpu_time_with_cupti(
                        calls[name],
                        dry_run_iters=4,
                        repeat_iters=16,
                        use_cuda_graph=True,
                        cold_l2_cache=True,
                    )
                )
        for name, entry in data.items():
            entry["round_medians_ms"] = [
                median(samples) for samples in entry["samples_ms"]
            ]
            entry["median_ms"] = median(entry["round_medians_ms"])
            entry["effective_weight_gbps"] = (
                result["resident_mib"][name] * 2**20 / (entry["median_ms"] * 1e6)
            )
        result["batches"][str(batch)] = {"quality": checks, "timing": data}
        (args.out / "results.json").write_text(json.dumps(result, indent=2) + "\n")
        print(
            batch,
            {n: round(d["median_ms"], 3) for n, d in data.items()},
            checks,
            flush=True,
        )


if __name__ == "__main__":
    main()
