import argparse
import json
import random
from collections.abc import Callable
from importlib.metadata import version
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory

import torch
import vllm
from cupti import cupti
from flashinfer.testing import bench_gpu_time_with_cupti
from safetensors import safe_open
from vllm import _custom_ops as ops
from vllm.config import VllmConfig, set_current_vllm_config
from vllm.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.quantization.auto_awq import (
    AutoAWQConfig,
    AutoAWQMarlinLinearMethod,
)
from vllm.model_executor.layers.quantization.awq_triton import awq_dequantize_triton

PROJECTIONS = {
    "qkv": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    "gate_up": ("mlp.gate_proj", "mlp.up_proj"),
    "out": ("self_attn.o_proj",),
    "down": ("mlp.down_proj",),
}


def load_projection(checkpoint, layer_index, names):
    with safe_open(checkpoint, framework="pt") as weights:
        tensors = [
            torch.cat(
                [
                    weights.get_tensor(f"model.layers.{layer_index}.{name}.{key}")
                    for name in names
                ],
                dim=1,
            ).cuda()
            for key in ("qweight", "scales", "qzeros")
        ]
    qweight, scales, qzeros = tensors
    return qweight, scales.half(), qzeros


def make_marlin(config, qweight, scales, qzeros):
    k, n = qweight.shape[0], scales.shape[1]
    layer = torch.nn.Module()
    method = AutoAWQMarlinLinearMethod(config)
    method.create_weights(layer, k, [n], k, n, torch.float16)
    for key, tensor in (("qweight", qweight), ("scales", scales), ("qzeros", qzeros)):
        # Marlin preprocessing can overwrite the original parameter storage.
        getattr(layer, key).data = tensor.clone()
    method.process_weights_after_loading(layer)
    if type(method.kernel).__name__ != "MarlinLinearKernel":
        raise RuntimeError(f"Expected Marlin, got {type(method.kernel).__name__}")
    return method, layer


def reference(x, qweight, scales, qzeros, group_size):
    shifts = torch.tensor([0, 16, 4, 20, 8, 24, 12, 28], device=x.device)
    # Sample 512 output columns across the whole projection.
    packed_cols = torch.linspace(
        0, qweight.shape[1] - 1, 64, device=x.device
    ).long()
    cols = (packed_cols[:, None] * 8 + torch.arange(8, device=x.device)).flatten()
    weights = ((qweight[:, packed_cols, None] >> shifts) & 15).flatten(1)
    zeros = ((qzeros[:, packed_cols, None] >> shifts) & 15).flatten(1)
    group = torch.arange(qweight.shape[0], device=x.device) // group_size
    dense = (weights - zeros[group]).float() * scales[group[:, None], cols].float()
    return cols, x[:16].float() @ dense


def peak_bytes(fn: Callable[[], torch.Tensor]) -> int:
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    baseline = torch.cuda.memory_allocated()
    result = fn()
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - baseline
    del result
    return extra


def benchmark_shape(qweight, scales, qzeros, marlin, layer, m, config, args, rng):
    k, n = qweight.shape[0], scales.shape[1]
    x = torch.randn(m, k, device="cuda", dtype=torch.float16)
    paths = {
        "marlin": lambda: marlin.apply(layer, x),
        "cuda_dequant_gemm": lambda: x @ ops.awq_dequantize(
            qweight, scales, qzeros, 0, 0, 0
        ),
        "triton_dequant_gemm": lambda: x @ awq_dequantize_triton(qweight, scales, qzeros),
    }
    cols, expected = reference(x, qweight, scales, qzeros, config.group_size)
    result = {}
    for name, fn in paths.items():
        actual = fn()[:16, cols].float()
        torch.testing.assert_close(
            actual, expected, atol=0.005, rtol=0.01,
            msg=lambda message: f"{name}, MKN={m, k, n}\n{message}",
        )
        result[name] = {
            "max_abs_error": (actual - expected).abs().max().item(),
            "peak_extra_bytes": peak_bytes(fn),
            "samples_ms": [],
        }
    orders = []
    for _ in range(args.rounds):
        order = list(paths)
        rng.shuffle(order)
        orders.append(order)
        for name in order:
            result[name]["samples_ms"].append(
                bench_gpu_time_with_cupti(
                    paths[name], dry_run_iters=5, repeat_iters=args.iters,
                    use_cuda_graph=True, cold_l2_cache=True,
                )
            )
    for data in result.values():
        data["round_medians_ms"] = [median(samples) for samples in data["samples_ms"]]
        data["median_ms"] = median(data["round_medians_ms"])
        data["effective_tflops"] = 2 * m * k * n / (data["median_ms"] * 1e9)
    return {"m": m, "k": k, "n": n, "orders": orders, "paths": result}


@torch.inference_mode()
def main():
    with TemporaryDirectory() as temp, set_current_vllm_config(VllmConfig()):
        init_distributed_environment(
            world_size=1, rank=0, local_rank=0,
            distributed_init_method=(Path(temp) / "store").as_uri(), backend="gloo",
        )
        initialize_model_parallel()
        try:
            run()
        finally:
            destroy_model_parallel()
            destroy_distributed_environment()


def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layer", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    assert cupti is not None and not vllm.envs.VLLM_USE_TRITON_AWQ
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    rng = random.Random(args.seed)
    config = AutoAWQConfig.from_config(
        json.loads((args.model / "config.json").read_text())["quantization_config"]
    )
    results = {
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "vllm": vllm.__version__,
        "triton": version("triton"),
        "flashinfer": version("flashinfer-python"),
        "cupti_python": version("cupti-python"),
        "model_snapshot": args.model.name,
        "layer": args.layer,
        "seed": args.seed,
        "rounds": args.rounds,
        "iters": args.iters,
        "rows": [],
    }
    for projection, names in PROJECTIONS.items():
        qw, scales, zeros = load_projection(args.model / "model.safetensors", args.layer, names)
        method, layer = make_marlin(config, qw, scales, zeros)
        for m in (512, 2048, 3584):
            row = benchmark_shape(qw, scales, zeros, method, layer, m, config, args, rng)
            row["projection"] = projection
            results["rows"].append(row)
            args.output.write_text(json.dumps(results, indent=2) + "\n")
            timings = {name: round(item["median_ms"], 3) for name, item in row["paths"].items()}
            print(projection, m, timings, flush=True)
        del method, layer


if __name__ == "__main__":
    main()
