import torch
import torch.nn.functional as F

from vllm.triton_utils import tl, triton

GROUP = 128


@triton.jit
def _embedding(
    ids, qs, scales, out, K: tl.constexpr, G: tl.constexpr, BK: tl.constexpr
):
    row = tl.load(ids + tl.program_id(0)).to(tl.int32)
    k = tl.arange(0, BK)
    q = tl.load(qs + row * K + k, k < K, 0).to(tl.float32)
    s = tl.load(scales + row * (K // G) + k // G, k < K, 0).to(tl.float32)
    tl.store(out + tl.program_id(0) * K + k, q * s, k < K)


@triton.jit
def _projection(
    x,
    qs,
    scales,
    out,
    N: tl.constexpr,
    K: tl.constexpr,
    M: tl.constexpr,
    G: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    n = tl.program_id(0) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    valid = (n[:, None] < N) & (k[None, :] < K)
    q = tl.load(qs + n[:, None] * K + k[None, :], valid, 0).to(tl.float32)
    scale = tl.load(scales + n[:, None] * (K // G) + k[None, :] // G, valid, 0).to(
        tl.float32
    )
    weight = (q * scale).to(tl.float16)
    for m in tl.static_range(M):
        activation = tl.load(x + m * K + k, k < K, 0)
        value = tl.sum(weight.to(tl.float32) * activation[None, :].to(tl.float32), 1)
        tl.store(out + m * N + n, value, n < N)


class SharedHead(torch.nn.Module):
    """One row-major INT8 matrix for both token lookup and logits."""

    def __init__(self, weight):
        super().__init__()
        self.n, self.k = weight.shape
        if self.k % GROUP or weight.dtype != torch.float16 or not weight.is_cuda:
            raise ValueError("Expected FP16 CUDA weights with K divisible by 128")
        self.register_buffer("codes", torch.empty_like(weight, dtype=torch.int8))
        self.register_buffer("scales", weight.new_empty((self.n, self.k // GROUP)))
        for start in range(0, self.n, 4096):
            end = min(start + 4096, self.n)
            values = weight[start:end].float().reshape(-1, self.k // GROUP, GROUP)
            scale = (values.abs().amax(dim=-1) / 127).clamp_min(2**-24).half()
            codes = (values / scale.float().unsqueeze(-1)).round().clamp(-127, 127)
            self.codes[start:end].copy_(codes.reshape(end - start, self.k))
            self.scales[start:end].copy_(scale)

    def lookup(self, ids):
        ids = ids.contiguous()
        out = self.scales.new_empty((*ids.shape, self.k))
        _embedding[(ids.numel(),)](
            ids,
            self.codes,
            self.scales,
            out,
            self.k,
            GROUP,
            triton.next_power_of_2(self.k),
            num_warps=4,
        )
        return out

    def project(self, x, tile=4, warps=4):
        x = x.reshape(-1, self.k).contiguous()
        out = x.new_empty((x.shape[0], self.n))
        _projection[(triton.cdiv(self.n, tile),)](
            x,
            self.codes,
            self.scales,
            out,
            self.n,
            self.k,
            x.shape[0],
            GROUP,
            tile,
            triton.next_power_of_2(self.k),
            num_warps=warps,
        )
        return out

    def forward(self, x):
        if x.numel() // self.k <= 12:
            return self.project(x).reshape(*x.shape[:-1], self.n)
        weight = (
            self.codes.reshape(self.n, -1, GROUP).to(torch.float16)
            * self.scales.unsqueeze(-1)
        ).flatten(1)
        return F.linear(x, weight)
