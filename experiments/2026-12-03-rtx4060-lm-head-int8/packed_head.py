import torch

from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils import (
    apply_gptq_marlin_linear,
    marlin_make_empty,
    marlin_permute_scales,
)
from vllm.scalar_type import scalar_types


class PackedHead(torch.nn.Module):
    """Symmetric INT8 weights with FP16 activations for the existing Marlin op."""

    def __init__(self, weight: torch.Tensor, group_size: int):
        super().__init__()
        self.n, self.k = weight.shape
        group = self.k if group_size == -1 else group_size
        packed = torch.empty(
            (self.k // 4, self.n), dtype=torch.int32, device=weight.device
        )
        scales = weight.new_empty((self.k // group, self.n))
        empty = marlin_make_empty(weight.device)
        shifts = torch.arange(0, 32, 8, dtype=torch.int32, device=weight.device)
        for start in range(0, self.n, 4096):
            rows = (
                weight[start : start + 4096].float().reshape(-1, self.k // group, group)
            )
            scale = (rows.abs().amax(dim=-1) / 127).clamp_min(2**-24).half()
            codes = (rows / scale.float().unsqueeze(-1)).round().clamp(-127, 127)
            codes = (codes.to(torch.int32) + 128).flatten(1)
            packed[:, start : start + rows.size(0)] = (
                (codes.reshape(-1, self.k // 4, 4) << shifts)
                .sum(dim=-1, dtype=torch.int32)
                .T
            )
            scales[:, start : start + rows.size(0)] = scale.T
        self.register_buffer(
            "weight", ops.gptq_marlin_repack(packed, self.k, self.n, 8)
        )
        self.register_buffer(
            "scales", marlin_permute_scales(scales, self.k, self.n, group)
        )
        self.register_buffer("zeros", empty)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return apply_gptq_marlin_linear(
            x,
            self.weight,
            self.scales,
            self.zeros,
            None,
            scalar_types.uint8b128,
            self.n,
            self.k,
        )
