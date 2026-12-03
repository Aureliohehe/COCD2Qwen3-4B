import argparse
import json
import random
from functools import wraps
from pathlib import Path
from statistics import median

import torch
from capture import PROMPTS
from model_ab import evaluate, install_int8_head, timed_batch
from vllm import LLM
from vllm.model_executor.layers.vocab_parallel_embedding import (
    UnquantizedEmbeddingMethod,
)
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

from packed_lookup import SharedPackedHead


class SharedEmbeddingMethod(UnquantizedEmbeddingMethod):
    requires_device_loading = False

    def __init__(self, packed):
        self.packed = packed

    def process_weights_after_loading(self, layer):
        pass

    def embedding(self, layer, input_):
        return self.packed.lookup(input_)

    def apply(self, layer, x, bias=None):
        logits = self.packed(x)
        return logits if bias is None else logits + bias


def install_shared(*, exact=False):
    if exact:
        from exact_lookup import ExactEmbeddingHead

        head_type = ExactEmbeddingHead
    else:
        head_type = SharedPackedHead
    original_load = Qwen3ForCausalLM.load_weights

    @wraps(original_load)
    @torch.no_grad()
    def load(self, weights):
        loaded = original_load(self, weights)
        embedding, lm_head = self.model.embed_tokens, self.lm_head
        assert embedding.weight is lm_head.weight
        assert embedding.tp_size == lm_head.tp_size == 1
        packed = head_type(embedding.weight)
        embedding.shared_packed = packed
        embedding.quant_method = lm_head.quant_method = SharedEmbeddingMethod(packed)
        embedding.weight = lm_head.weight = None
        resident = sum(t.numel() * t.element_size() for t in packed.buffers())
        print(f"SHARED_PACK_RESIDENT_BYTES={resident}", flush=True)
        return loaded

    Qwen3ForCausalLM.load_weights = load


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("mode", choices=("fp16", "separate", "shared", "exact"))
    parser.add_argument("--arc", type=Path, required=True)
    args = parser.parse_args()
    if args.mode in ("shared", "exact"):
        install_shared(exact=args.mode == "exact")
    elif args.mode == "separate":
        install_int8_head()
    llm = LLM(
        model=args.model,
        max_model_len=1024,
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=0.64,
        enable_prefix_caching=False,
        attention_config={"backend": "FLASH_ATTN"},
    )
    tokenizer = llm.get_tokenizer()
    prompts = [
        {"prompt_token_ids": tokenizer.encode(text, add_special_tokens=False)}
        for text in PROMPTS[:8]
    ]
    for batch in (1, 8):
        timed_batch(llm.llm_engine, prompts[:batch], f"warm-{batch}", 12)
    result = {"mode": args.mode, "batches": {"1": [], "8": []}}
    rng = random.Random(0)
    for iteration in range(6):
        order = [1, 8]
        rng.shuffle(order)
        for batch in order:
            row = timed_batch(
                llm.llm_engine, prompts[:batch], f"{iteration}-{batch}", 48
            )
            result["batches"][str(batch)].append(row)
        print(
            iteration,
            {
                n: round(median(rows[-1]["itl_ms"]), 2)
                for n, rows in result["batches"].items()
            },
            flush=True,
        )
    result["arc"] = evaluate(llm, args.arc)
    args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
