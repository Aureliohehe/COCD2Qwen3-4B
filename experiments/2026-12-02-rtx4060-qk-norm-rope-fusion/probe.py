import json
import sys
import time
from pathlib import Path

import numpy as np
from vllm import LLM, SamplingParams


def main():
    root, mode, phase, model = sys.argv[1:]
    output = Path(root)
    engine = LLM(
        model=model,
        max_model_len=4096,
        max_num_seqs=2,
        gpu_memory_utilization=0.65,
        enable_prefix_caching=False,
        attention_config={"backend": "FLASH_ATTN"},
        compilation_config={
            "custom_ops": ["none", "+rotary_embedding"],
            "pass_config": {"enable_qk_norm_rope_fusion": mode == "on"},
        },
        profiler_config={
            "profiler": "torch",
            "torch_profiler_dir": str(output / "trace"),
            "torch_profiler_with_stack": False,
            "torch_profiler_dump_cuda_time_total": False,
        },
    )
    tokens = np.random.default_rng(0).integers(0, 10000, (2, 512)).tolist()
    prompts = [{"prompt_token_ids": row} for row in tokens]
    if phase == "probe":
        params = SamplingParams(max_tokens=32, ignore_eos=True, temperature=0)
        engine.generate(prompts, params, use_tqdm=False)
        engine.start_profile(profile_prefix=f"fusion_{mode}")
        try:
            responses = engine.generate(prompts, params, use_tqdm=False)
        finally:
            engine.stop_profile()
        ids = [response.outputs[0].token_ids for response in responses]
        assert len(ids) == 2 and all(len(row) == 32 for row in ids)
        (output / "probe-tokens.json").write_text(json.dumps(ids, indent=2) + "\n")
        return

    params = SamplingParams(max_tokens=128, ignore_eos=True, temperature=0)
    results = []
    for batch in (1, 2):
        for _ in range(3):
            engine.generate(prompts[:batch], params, use_tqdm=False)
        samples = []
        for _ in range(10):
            start = time.perf_counter()
            responses = engine.generate(prompts[:batch], params, use_tqdm=False)
            samples.append(time.perf_counter() - start)
            assert len(responses) == batch
            assert all(len(response.outputs[0].token_ids) == 128 for response in responses)
        results.append({
            "batch": batch,
            "latencies_s": samples,
            "p50_s": float(np.percentile(samples, 50)),
            "p95_s": float(np.percentile(samples, 95)),
            "output_tokens_per_s": batch * 128 * len(samples) / sum(samples),
        })
        print(f"{mode} batch={batch}: {results[-1]}", flush=True)
    (output / "latency.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
