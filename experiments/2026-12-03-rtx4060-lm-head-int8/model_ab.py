import argparse
import json
import random
import time
from functools import wraps
from pathlib import Path
from statistics import median

import torch
from capture import PROMPTS
from packed_head import PackedHead

from vllm import LLM, SamplingParams
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM
from vllm.sampling_params import RequestOutputKind


def install_int8_head():
    original_load = Qwen3ForCausalLM.load_weights
    original_apply = LogitsProcessor._apply_head

    @wraps(original_load)
    @torch.no_grad()
    def load(self, weights):
        loaded = original_load(self, weights)
        assert self.lm_head.weight is self.model.embed_tokens.weight
        self.logits_processor.packed_head = PackedHead(
            self.lm_head.weight, group_size=128
        )
        print("PACKED_HEAD_INT8_G128", flush=True)
        return loaded

    @wraps(original_apply)
    def apply(self, lm_head, hidden_states, embedding_bias):
        head = getattr(self, "packed_head", None)
        if head is not None and hidden_states.shape[0] <= 8 and embedding_bias is None:
            return head(hidden_states)
        return original_apply(self, lm_head, hidden_states, embedding_bias)

    Qwen3ForCausalLM.load_weights = load
    LogitsProcessor._apply_head = apply


def timed_batch(engine, prompts, run_id, tokens):
    params = SamplingParams(
        temperature=0,
        max_tokens=tokens,
        ignore_eos=True,
        detokenize=False,
        output_kind=RequestOutputKind.DELTA,
    )
    output = {f"{run_id}-{i}": [] for i in range(len(prompts))}
    request_ids = list(output)
    start = time.perf_counter()
    for request_id, prompt in zip(request_ids, prompts, strict=True):
        engine.add_request(request_id, prompt, params)
    arrivals = {request_id: [] for request_id in output}
    while engine.has_unfinished_requests():
        items = engine.step()
        now = time.perf_counter()
        for item in items:
            token_ids = item.outputs[0].token_ids
            if token_ids:
                assert len(token_ids) == 1
                arrivals[item.request_id].append(now)
                output[item.request_id].extend(token_ids)
    assert all(len(item) == tokens for item in output.values())
    return {
        "wall_ms": 1000 * (max(item[-1] for item in arrivals.values()) - start),
        "ttft_ms": [1000 * (item[0] - start) for item in arrivals.values()],
        "itl_ms": [
            1000 * (after - before)
            for item in arrivals.values()
            for before, after in zip(item, item[1:])
        ],
        "tokens": list(output.values()),
    }


def evaluate(llm, dataset):
    tokenizer = llm.get_tokenizer()
    answer_tokens = [
        tokenizer.encode(" " + label, add_special_tokens=False) for label in "ABCD"
    ]
    assert all(len(ids) == 1 for ids in answer_tokens)
    answer_ids = [ids[0] for ids in answer_tokens]
    params = SamplingParams(
        temperature=0,
        max_tokens=1,
        allowed_token_ids=answer_ids,
        detokenize=False,
    )
    rows = json.loads(dataset.read_text())
    prompts = []
    for row in rows:
        choices = "\n".join(
            f"{label}. {option}"
            for label, option in zip("ABCD", row["choices"]["text"], strict=True)
        )
        prompts.append(f"Question: {row['question']}\n{choices}\nAnswer:")
    predictions = llm.generate(prompts, params, use_tqdm=False)
    return [
        {
            "id": row["id"],
            "predicted": answer_ids.index(result.outputs[0].token_ids[0]),
            "target": row["choices"]["label"].index(row["answerKey"]),
        }
        for row, result in zip(rows, predictions, strict=True)
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    parser.add_argument("mode", choices=("fp16", "int8"))
    parser.add_argument("--arc", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if args.mode == "int8":
        install_int8_head()
    llm = LLM(
        model=args.model,
        max_model_len=1024,
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        gpu_memory_utilization=0.64,
        enable_prefix_caching=False,
        enforce_eager=args.eager,
        attention_config={"backend": "FLASH_ATTN"},
    )
    engine = llm.llm_engine
    tokenizer = llm.get_tokenizer()
    prompts = [
        {"prompt_token_ids": tokenizer.encode(text, add_special_tokens=False)}
        for text in PROMPTS
    ]
    batches = {1: prompts[:1], 2: prompts[:2], 8: prompts[:8]}
    result = {"mode": args.mode, "eager": args.eager, "batches": {}}
    for batch, inputs in batches.items():
        for i in range(2):
            timed_batch(engine, inputs, f"warm-{batch}-{i}", 12)
        result["batches"][str(batch)] = []
    rng = random.Random(args.seed)
    for iteration in range(6):
        order = list(batches)
        rng.shuffle(order)
        for batch in order:
            run = timed_batch(engine, batches[batch], f"run-{batch}-{iteration}", 48)
            result["batches"][str(batch)].append(run)
        print(
            iteration,
            {
                b: round(median(v[-1]["itl_ms"]), 2)
                for b, v in result["batches"].items()
            },
            flush=True,
        )
    result["arc"] = [] if args.arc is None else evaluate(llm, args.arc)
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
