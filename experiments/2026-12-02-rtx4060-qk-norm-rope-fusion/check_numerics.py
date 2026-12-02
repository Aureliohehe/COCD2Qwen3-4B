import json
import sys
from pathlib import Path

import torch
from safetensors import safe_open
from vllm import _custom_ops
from vllm.ir.ops.layernorm import rms_norm


def fp32_reference(values, weight, eps, head_dim, cos, sin):
    heads = values.reshape(values.shape[0], -1, head_dim).float()
    normalized = heads * (heads.square().mean(-1, keepdim=True) + eps).rsqrt()
    normalized = normalized * weight.float()
    left, right = normalized.chunk(2, dim=-1)
    return torch.cat((left * cos - right * sin, right * cos + left * sin), dim=-1).half()


@torch.inference_mode()
def main():
    model = Path(sys.argv[1])
    config = json.loads((model / "config.json").read_text())
    heads = config["num_attention_heads"]
    kv_heads = config["num_key_value_heads"]
    head_dim = config["head_dim"]
    eps = config["rms_norm_eps"]
    theta = config["rope_theta"]
    torch.manual_seed(0)
    inv = theta ** (-torch.arange(0, head_dim, 2, device="cuda", dtype=torch.float32) / head_dim)
    freq = torch.outer(torch.arange(4096, device="cuda", dtype=torch.float32), inv)
    cache = torch.cat((freq.cos(), freq.sin()), dim=-1).half()
    sizes = (heads * head_dim, kv_heads * head_dim, kv_heads * head_dim)
    result = []
    with safe_open(model / "model.safetensors", framework="pt", device="cpu") as weights:
        for layer in (0, config["num_hidden_layers"] - 1):
            prefix = f"model.layers.{layer}.self_attn."
            q_weight = weights.get_tensor(f"{prefix}q_norm.weight").to("cuda", torch.float16)
            k_weight = weights.get_tensor(f"{prefix}k_norm.weight").to("cuda", torch.float16)
            for count in (1, 2, 512, 1024):
                positions = torch.arange(count, device="cuda") * (4096 // count)
                if count == 1:
                    positions.fill_(3584)
                qkv = torch.randn(count, sum(sizes), device="cuda", dtype=torch.float16)
                fused = qkv.clone()
                torch.ops._C.fused_qk_norm_rope.default(
                    fused, heads, kv_heads, kv_heads, head_dim, eps, q_weight,
                    k_weight, cache, True, positions, -1,
                )
                q, k, v = qkv.split(sizes, dim=-1)
                fused_q, fused_k, fused_v = fused.split(sizes, dim=-1)
                cos, sin = cache[positions].float().unsqueeze(1).chunk(2, dim=-1)
                unfused_q = rms_norm(q.reshape(count, heads, head_dim), q_weight, eps)
                unfused_k = rms_norm(k.reshape(count, kv_heads, head_dim), k_weight, eps)
                unfused_q = unfused_q.reshape_as(q).contiguous()
                unfused_k = unfused_k.reshape_as(k).contiguous()
                _custom_ops.rotary_embedding(
                    positions, unfused_q, unfused_k, head_dim, cache, True
                )
                row = {"layer": layer, "tokens": count}
                for name, tensor, actual, unfused, weight in (
                    ("q", q, fused_q, unfused_q, q_weight),
                    ("k", k, fused_k, unfused_k, k_weight),
                ):
                    expected = fp32_reference(tensor, weight, eps, head_dim, cos, sin)
                    expected = expected.reshape_as(actual)
                    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)
                    diff = (actual.float() - unfused.float()).abs()
                    tolerance = 2e-3 + 2e-3 * unfused.float().abs()
                    row[name] = {
                        "elements": actual.numel(),
                        "max_abs_fused_vs_unfused": diff.max().item(),
                        "outside_unfused_tolerance": (diff > tolerance).sum().item(),
                        "max_abs_fused_vs_fp32_ref": (actual.float() - expected.float()).abs().max().item(),
                        "max_abs_unfused_vs_fp32_ref": (unfused.float() - expected.float()).abs().max().item(),
                    }
                torch.testing.assert_close(fused_v, v, atol=0, rtol=0)
                result.append(row)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
