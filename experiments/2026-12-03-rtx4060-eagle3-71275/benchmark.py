"""Fixed-batch AWQ reproduction inspired by vLLM issue #71275."""

import argparse
import json
import time
from pathlib import Path

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

CASES = (
    ("海港园", 18, "周一", "西门"),
    ("春山园", 21, "周二", "东门"),
    ("柳湾园", 16, "周三", "南门"),
    ("青峰园", 23, "周四", "北门"),
    ("松雨园", 19, "周五", "西门"),
    ("清河园", 24, "周六", "东门"),
    ("星辰园", 17, "周日", "南门"),
    ("云台园", 26, "周三", "北门"),
)
ENGLISH_TOPICS = (
    "a digital library search",
    "a restaurant waiting list",
    "a shared calendar",
    "an overnight train delay",
    "a community park cleanup",
    "an online course discussion",
    "a grocery pickup order",
    "a museum ticket reservation",
)
SCHEMA = {
    "type": "object",
    "properties": {
        "site": {"type": "string"},
        "fee": {"type": "integer"},
        "day": {"type": "string"},
        "entrance": {"type": "string"},
        "summary": {"type": "string"},
    },
    "required": ["site", "fee", "day", "entrance", "summary"],
    "additionalProperties": False,
}


def prompts(tokenizer, workload):
    result = []
    for topic, (site, fee, day, entrance) in zip(ENGLISH_TOPICS, CASES, strict=True):
        if workload == "english":
            text = f"Explain how to handle unexpected changes in {topic}. Give three examples."
        else:
            text = (
                f"参考资料：{site}本周{day}起对外开放，门票为{fee}元，"
                f"访客只能从{entrance}入场。开园首日照常接待，售票窗口位于入口外。"
                "市民来信：我想带家人去这个园区，在哪里进门、什么时候营业、票价多少？"
            )
            if workload == "json":
                text += "请用 JSON 输出园区、票价、开园日、入口和简短中文说明。"
            else:
                text += "请根据参考资料用中文回复，并说明当天如何购票入园。"
        result.append(
            {
                "prompt_token_ids": tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_dict=False,
                )
            }
        )
    return result


def counters(llm):
    names = ("num_drafts", "num_draft_tokens", "num_accepted_tokens")
    metrics = llm.get_metrics()
    return {
        name: sum(
            metric.value
            for metric in metrics
            if metric.name == f"vllm:spec_decode_{name}"
        )
        for name in names
    }


def measure(llm, inputs, params, batch_size, workload):
    before = counters(llm)
    elapsed = 0.0
    rows = []
    for offset in range(0, len(inputs), batch_size):
        start = time.perf_counter()
        outputs = llm.generate(
            inputs[offset : offset + batch_size], params, use_tqdm=False
        )
        elapsed += time.perf_counter() - start
        for output in outputs:
            completion = output.outputs[0]
            tokens = list(completion.token_ids)
            metrics = output.metrics
            assert metrics.first_token_ts and metrics.last_token_ts
            parsed = None
            if workload == "json":
                try:
                    parsed = json.loads(completion.text)
                except json.JSONDecodeError:
                    pass
            rows.append(
                {
                    "tokens": tokens,
                    "ttft_ms": 1000 * metrics.first_token_latency,
                    "tpot_ms": 1000
                    * (metrics.last_token_ts - metrics.first_token_ts)
                    / (len(tokens) - 1)
                    if len(tokens) > 1
                    else None,
                    "json": parsed,
                    "preemptions": metrics.num_preemptions,
                }
            )
    after = counters(llm)
    delta = {name: after[name] - count for name, count in before.items()}
    return {"elapsed_s": elapsed, "counters": delta, "requests": rows}


def create_llm(model, speculation):
    return LLM(
        model=model,
        speculative_config=speculation,
        max_model_len=1024,
        max_num_seqs=8,
        max_num_batched_tokens=1024,
        kv_cache_memory_bytes=768 * 1024**2,
        gpu_memory_utilization=0.68,
        enable_prefix_caching=False,
        disable_log_stats=False,
        attention_config={"backend": "FLASH_ATTN"},
        structured_outputs_config={"backend": "xgrammar"},
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--draft")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    speculation = None
    if args.draft:
        speculation = {
            "method": "eagle3",
            "model": args.draft,
            "num_speculative_tokens": 3,
        }
    llm = create_llm(args.model, speculation)
    result = {"model": args.model, "draft": args.draft, "rows": []}
    for workload in ("english", "chinese", "json"):
        inputs = prompts(llm.get_tokenizer(), workload)
        params = SamplingParams(
            temperature=0,
            max_tokens=64 if workload != "json" else 128,
            ignore_eos=workload != "json",
            structured_outputs=StructuredOutputsParams(json=SCHEMA)
            if workload == "json"
            else None,
        )
        for batch_size in (1, 4):
            llm.generate(inputs[:batch_size], params, use_tqdm=False)
        for trial in range(args.rounds):
            for batch_size in (1, 4) if trial % 2 == 0 else (4, 1):
                row = measure(llm, inputs, params, batch_size, workload)
                result["rows"].append(
                    {
                        "workload": workload,
                        "batch": batch_size,
                        "trial": trial,
                        **row,
                    }
                )
                args.output.write_text(
                    json.dumps(result, indent=2, ensure_ascii=False) + "\n"
                )
                print(
                    workload,
                    batch_size,
                    trial,
                    row["elapsed_s"],
                    row["counters"],
                    flush=True,
                )


if __name__ == "__main__":
    main()
