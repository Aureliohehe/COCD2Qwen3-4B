import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open

GROUP = 128
CHUNK = 2048
WIDTHS = (4, 5, 6, 7, 8)


def ordered_bf16(bits):
    magnitude = bits & 0x7FFF
    return torch.where(bits >= 0x8000, -magnitude, magnitude)


def raw_bf16(ordered):
    return torch.where(ordered < 0, -ordered | 0x8000, ordered)


@torch.inference_mode()
def main():
    model, output = map(Path, sys.argv[1:])
    with safe_open(model / "model.safetensors", framework="pt") as file:
        source = file.get_tensor("model.embed_tokens.weight")
    assert source.dtype == torch.bfloat16
    n, k = source.shape
    assert k % GROUP == 0 and k <= 65536
    histogram = torch.zeros(256, dtype=torch.int64, device="cuda")
    overflow = torch.zeros((), dtype=torch.int64, device="cuda")
    exact = torch.zeros((), dtype=torch.int64, device="cuda")
    escaped = {width: torch.zeros_like(exact) for width in WIDTHS}
    peak_delta = torch.zeros((), dtype=torch.int32, device="cuda")
    negative_zeros = torch.zeros_like(exact)
    for first in range(0, n, CHUNK):
        checkpoint = source[first : first + CHUNK].cuda()
        if not torch.isfinite(checkpoint).all().item():
            raise ValueError("Expected finite embedding values")
        bits = checkpoint.view(torch.int16).int() & 0xFFFF
        histogram += torch.bincount(((bits >> 7) & 255).flatten(), minlength=256)
        fp16 = checkpoint.half()
        overflow += (
            fp16.bfloat16().view(torch.int16) != checkpoint.view(torch.int16)
        ).sum()

        values = fp16.float().reshape(-1, k // GROUP, GROUP)
        scales = (values.abs().amax(dim=-1) / 127).clamp_min(2**-24).half()
        quantized = (values / scales.float().unsqueeze(-1)).round().clamp(-127, 127)
        # Match the current packed lookup's FP16 output before casting to BF16.
        predicted = (
            (quantized * scales.float().unsqueeze(-1)).flatten(1).half().bfloat16()
        )
        pred_bits = predicted.view(torch.int16).int() & 0xFFFF
        negative_zero = bits == 0x8000
        negative_zeros += negative_zero.sum()
        delta = ordered_bf16(bits) - ordered_bf16(pred_bits)
        peak_delta = torch.maximum(peak_delta, delta.abs().max())
        exact += (pred_bits == bits).sum()
        for width in WIDTHS:
            limit = (1 << (width - 1)) - 1
            exception = (delta.abs() > limit) | negative_zero
            escaped[width] += exception.sum()
            payload = torch.where(exception, 2 * limit + 1, delta + limit)
            # Verify the fixed-width representation and exception selection for all weights.
            decoded = raw_bf16(ordered_bf16(pred_bits) + payload - limit)
            restored = torch.where(payload == 2 * limit + 1, bits, decoded)
            torch.testing.assert_close(restored, bits, atol=0, rtol=0)

    count = n * k
    head_bytes = count + 2 * n * (k // GROUP) + 2176
    row_offsets = 4 * (n + 1)
    info = {
        "snapshot": model.name,
        "weight_shape": [n, k],
        "fp16_mib": 2 * count / 2**20,
        "shared_marlin_mib": head_bytes / 2**20,
        "separate_fp16_and_marlin_mib": (2 * count + head_bytes - 2176) / 2**20,
        "bf16_not_preserved_by_fp16_roundtrip": overflow.item(),
        "prediction_bf16_exact": exact.item(),
        "max_ordered_residual": peak_delta.item(),
        "negative_zeros": negative_zeros.item(),
        "exponent_counts": histogram.tolist(),
        "residual_candidates": {},
    }
    for width, exceptions in escaped.items():
        exceptions = exceptions.item()
        packed = (count * width + 7) // 8
        exception_bytes = exceptions * 4  # uint16 column, uint16 raw BF16
        extra = packed + row_offsets + exception_bytes
        info["residual_candidates"][width] = {
            "exceptions": exceptions,
            "exception_percent": 100 * exceptions / count,
            "residual_mib": extra / 2**20,
            "total_mib": (head_bytes + extra) / 2**20,
            "all_values_restored_exactly": count,
        }
    output.write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    main()
