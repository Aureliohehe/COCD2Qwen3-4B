import torch
from packed_head import PackedHead

from vllm.model_executor.layers.quantization.utils.marlin_utils import get_scale_perms
from vllm.model_executor.layers.quantization.utils.marlin_utils_test import (
    get_weight_perm,
)
from vllm.triton_utils import tl, triton

GROUP = 128


@triton.jit
def _lookup_marlin(
    ids,
    packed,
    scales,
    inverse_tile,
    inverse_scale,
    out,
    N: tl.constexpr,
    K: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    token = tl.program_id(0)
    vocab = tl.load(ids + token).to(tl.int32)
    k = tl.arange(0, BK)
    # Recover a logical (k, vocab) entry from its permuted 16 x 16 tile.
    before = (vocab // 16) * 256 + (k % 16) * 16 + vocab % 16
    offset = tl.load(inverse_tile + before % 1024)
    after = before // 1024 * 1024 + offset
    word = tl.load(packed + k // 16 * (N * 4) + after // 4, k < K, 0)
    code = ((word >> ((after % 4) * 8)) & 255) - 128
    scale_col = vocab // 64 * 64 + tl.load(inverse_scale + vocab % 64)
    scale = tl.load(scales + k // GROUP * N + scale_col, k < K, 0)
    tl.store(out + token * K + k, code.to(tl.float32) * scale.to(tl.float32), k < K)


class SharedPackedHead(PackedHead):
    """Lookup directly from the same groupwise Marlin INT8 allocation as logits."""

    def __init__(self, weight):
        super().__init__(weight, GROUP)
        if self.k % GROUP or self.n % 64:
            raise ValueError("Expected K divisible by 128 and N divisible by 64")
        scale_order, _ = get_scale_perms()
        self.register_buffer(
            "inverse_tile", get_weight_perm(8).argsort().to(weight.device, torch.int16)
        )
        self.register_buffer(
            "inverse_scale",
            torch.tensor(scale_order).argsort().to(weight.device, torch.int16),
        )

    def lookup(self, ids):
        ids = ids.contiguous()
        out = self.scales.new_empty((*ids.shape, self.k))
        if ids.numel():
            _lookup_marlin[(ids.numel(),)](
                ids,
                self.weight,
                self.scales,
                self.inverse_tile,
                self.inverse_scale,
                out,
                self.n,
                self.k,
                triton.next_power_of_2(self.k),
                GROUP,
                num_warps=4,
            )
        return out
