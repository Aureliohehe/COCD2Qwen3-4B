import torch
from vllm.triton_utils import tl, triton

from packed_lookup import SharedPackedHead


@triton.jit
def _restore_regular(ids, predicted, residual, out, K: tl.constexpr, BK: tl.constexpr):
    token = tl.program_id(0)
    vocab = tl.load(ids + token).to(tl.int32)
    k = tl.program_id(1) * BK + tl.arange(0, BK)
    byte = k * 5 // 8
    stride: tl.constexpr = K * 5 // 8
    low = tl.load(residual + vocab * stride + byte, k < K, 0).to(tl.int32)
    high = tl.load(residual + vocab * stride + byte + 1, byte + 1 < stride, 0).to(
        tl.int32
    )
    payload = ((low | (high << 8)) >> (k * 5 % 8)) & 31
    base = tl.load(predicted + token * K + k, k < K, 0).to(tl.bfloat16)
    bits = base.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    magnitude = bits & 0x7FFF
    ordered = tl.where(bits >= 0x8000, -magnitude, magnitude) + payload - 15
    raw = tl.where(ordered < 0, (-ordered) | 0x8000, ordered)
    value = raw.to(tl.int16).to(tl.bfloat16, bitcast=True)
    tl.store(out + token * K + k, value.to(tl.float16), (k < K) & (payload != 31))


@triton.jit
def _restore_exceptions(
    ids, offsets, exceptions, out, K: tl.constexpr, BLOCK: tl.constexpr
):
    token = tl.program_id(0)
    vocab = tl.load(ids + token).to(tl.int32)
    start = tl.load(offsets + vocab)
    end = tl.load(offsets + vocab + 1)
    for begin in range(start, end, BLOCK):
        indices = begin + tl.arange(0, BLOCK)
        encoded = tl.load(exceptions + indices, indices < end, 0)
        column = encoded >> 16
        value = (encoded & 0xFFFF).to(tl.int16).to(tl.bfloat16, bitcast=True)
        tl.store(out + token * K + column, value.to(tl.float16), indices < end)


def _ordered(bits):
    magnitude = bits & 0x7FFF
    return torch.where(bits >= 0x8000, -magnitude, magnitude)


class ExactEmbeddingHead(SharedPackedHead):
    """Shared INT8 projection and exactly restored checkpoint FP16 embeddings."""

    def __init__(self, checkpoint):
        if (
            checkpoint.dtype not in (torch.float16, torch.bfloat16)
            or not checkpoint.is_cuda
        ):
            raise ValueError(
                "Expected CUDA embedding weights loaded from a BF16 checkpoint"
            )
        super().__init__(checkpoint.half())
        residual = torch.empty(
            (self.n, self.k * 5 // 8), dtype=torch.uint8, device=checkpoint.device
        )
        row_counts = torch.empty(self.n, dtype=torch.int32, device=checkpoint.device)
        exceptions = []
        bit_shifts = 5 * torch.arange(8, dtype=torch.int64, device=checkpoint.device)
        byte_shifts = 8 * torch.arange(5, dtype=torch.int64, device=checkpoint.device)
        for start in range(0, self.n, 2048):
            end = min(start + 2048, self.n)
            ids = torch.arange(start, end, device=checkpoint.device)
            predicted = super().lookup(ids).bfloat16().view(torch.int16).int() & 0xFFFF
            source = checkpoint[start:end]
            target = source.bfloat16()
            if source.dtype == torch.float16 and not torch.equal(
                target.half().view(torch.int16), source.view(torch.int16)
            ):
                raise ValueError("Embedding weights do not round-trip through BF16")
            bits = target.view(torch.int16).int() & 0xFFFF
            delta = _ordered(bits) - _ordered(predicted)
            special = (delta.abs() > 15) | (bits == 0x8000)
            symbol = torch.where(special, 31, delta + 15).to(torch.int64)
            packed = (symbol.reshape(end - start, -1, 8) << bit_shifts).sum(dim=-1)
            residual[start:end] = (
                (packed.unsqueeze(-1) >> byte_shifts).byte().flatten(1)
            )
            row_counts[start:end] = special.sum(dim=1, dtype=torch.int32)
            rows, cols = special.nonzero(as_tuple=True)
            exceptions.append((cols.int() << 16) | bits[rows, cols])
        self.register_buffer("residual", residual)
        self.register_buffer(
            "exception_offsets",
            torch.cat(
                (row_counts.new_zeros(1), row_counts.cumsum(0, dtype=torch.int32))
            ),
        )
        self.register_buffer("exceptions", torch.cat(exceptions))

    def lookup(self, ids):
        ids = ids.contiguous()
        predicted = super().lookup(ids)
        out = torch.empty_like(predicted)
        if ids.numel():
            _restore_regular[(ids.numel(), triton.cdiv(self.k, 512))](
                ids, predicted, self.residual, out, self.k, 512
            )
            _restore_exceptions[(ids.numel(),)](
                ids, self.exception_offsets, self.exceptions, out, self.k, 128
            )
        return out
