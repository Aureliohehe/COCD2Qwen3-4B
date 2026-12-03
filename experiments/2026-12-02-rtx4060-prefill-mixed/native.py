import json
import random
import sys
import time
from pathlib import Path
from statistics import median

import torch
from vllm import LLM, SamplingParams


def main():
    out, model = Path(sys.argv[1]), sys.argv[2]
    engine = LLM(
        model=model, max_model_len=4096, max_num_seqs=2,
        gpu_memory_utilization=0.65, enable_prefix_caching=False,
        attention_config={"backend": "FLASH_ATTN"},
    )
    shapes = (63, 64, 65, 127, 128, 129)
    prompts = {n: [{"prompt_token_ids": [123] * n}] for n in shapes}
    params = SamplingParams(max_tokens=1, temperature=0, ignore_eos=True)

    def generate(n):
        result = engine.generate(prompts[n], params, use_tqdm=False)
        assert len(result) == 1 and len(result[0].outputs[0].token_ids) == 1

    for shape in shapes:
        for _ in range(3):
            generate(shape)

    order_rng = random.Random(0)
    results = {n: {"samples_us": [], "round_medians_us": []} for n in shapes}
    for round_number in range(1, 6):
        order = list(shapes)
        order_rng.shuffle(order)
        for n in order:
            samples = []
            for _ in range(10):
                start = time.perf_counter()
                generate(n)
                samples.append((time.perf_counter() - start) * 1e6)
            results[n]["samples_us"].append(samples)
            results[n]["round_medians_us"].append(median(samples))
        print("ROUND", round_number, {n: round(results[n]["round_medians_us"][-1], 2) for n in shapes}, flush=True)

    for n in (64, 65, 128, 129):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
        ) as profile:
            generate(n)
            torch.cuda.synchronize()
        profile.export_chrome_trace(str(out / f"p{n}.trace.json"))
    (out / "latency.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
