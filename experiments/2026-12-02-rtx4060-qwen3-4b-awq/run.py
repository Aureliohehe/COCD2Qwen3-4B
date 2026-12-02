import json
import sys
import time
from pathlib import Path

import numpy as np
from vllm import LLM, SamplingParams

output = Path(sys.argv[1])


def main():
    engine = LLM(
        model="Qwen/Qwen3-4B-AWQ",
        max_model_len=4096,
        max_num_seqs=2,
        gpu_memory_utilization=0.65,
        enable_prefix_caching=False,
        profiler_config={
            "profiler": "torch",
            "torch_profiler_dir": str(output / "trace"),
            "torch_profiler_with_stack": False,
            "torch_profiler_dump_cuda_time_total": False,
        },
    )
    tokens = np.random.default_rng(0).integers(0, 10000, size=(2, 512))
    prompts = [{"prompt_token_ids": row.tolist()} for row in tokens]
    results = []
    for name, options in (
        ("baseline", {"temperature": 1.0}),
        ("topk_topp", {"temperature": 0.6, "top_k": 20, "top_p": 0.95}),
    ):
        params = SamplingParams(max_tokens=128, ignore_eos=True, **options)
        for batch in (1, 2):
            print(f"Warmup: {name} batch={batch}", flush=True)
            for _ in range(5):
                engine.generate(prompts[:batch], params, use_tqdm=False)
            latencies = []
            start_epoch = time.time()
            for _ in range(20):
                start = time.perf_counter()
                responses = engine.generate(prompts[:batch], params, use_tqdm=False)
                latencies.append(time.perf_counter() - start)
                assert len(responses) == batch
                assert all(len(response.outputs[0].token_ids) == 128 for response in responses)
            result = {
                "mode": name,
                "batch": batch,
                "start_epoch": start_epoch,
                "end_epoch": time.time(),
                "latencies_s": latencies,
                "mean_s": float(np.mean(latencies)),
                "p50_s": float(np.percentile(latencies, 50)),
                "p95_s": float(np.percentile(latencies, 95)),
                "output_tokens_per_s": batch * 128 * len(latencies) / sum(latencies),
            }
            results.append(result)
            (output / "latency.json").write_text(json.dumps(results, indent=2) + "\n")
            print(f"Result: {name} batch={batch}: {result['mean_s']:.4f} s", flush=True)
    for batch in (1, 2):
        params = SamplingParams(
            max_tokens=32, ignore_eos=True, temperature=0.6, top_k=20, top_p=0.95
        )
        print(f"Profile: topk_topp batch={batch}", flush=True)
        engine.start_profile(profile_prefix=f"sampled_b{batch}")
        try:
            engine.generate(prompts[:batch], params, use_tqdm=False)
        finally:
            engine.stop_profile()


if __name__ == "__main__":
    main()
