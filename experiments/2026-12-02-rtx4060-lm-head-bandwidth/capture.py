import json
import sys
from collections import Counter
from functools import wraps
from pathlib import Path

import torch
from vllm import LLM, SamplingParams
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM


def main():
    root, model = Path(sys.argv[1]), sys.argv[2]
    observed = Counter()
    active = False

    def mark(method, original):
        @wraps(original)
        def wrapped(self, hidden_states, *args, **kwargs):
            if not active:
                return original(self, hidden_states, *args, **kwargs)
            weight = self.lm_head.weight
            record = (
                method, tuple(hidden_states.shape), str(hidden_states.dtype),
                tuple(weight.shape), str(weight.dtype),
                self.lm_head.quant_method.__class__.__name__,
            )
            observed[record] += 1
            with torch.profiler.record_function(f"QWEN_LM_HEAD/{method}"):
                return original(self, hidden_states, *args, **kwargs)
        return wrapped

    for name in ("compute_logits", "compute_logits_local"):
        if hasattr(Qwen3ForCausalLM, name):
            setattr(Qwen3ForCausalLM, name, mark(name, getattr(Qwen3ForCausalLM, name)))
    engine = LLM(
        model=model, max_model_len=4096, max_num_seqs=2,
        gpu_memory_utilization=0.65, enable_prefix_caching=False,
        attention_config={"backend": "FLASH_ATTN"},
    )
    params = SamplingParams(temperature=0, max_tokens=32, ignore_eos=True)
    for batch in (1, 2):
        prompts = [{"prompt_token_ids": [123 + i] * 512} for i in range(batch)]
        engine.generate(prompts, params, use_tqdm=False)
        observed.clear()
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=False, with_stack=False,
        ) as profiler:
            active = True
            try:
                responses = engine.generate(prompts, params, use_tqdm=False)
                torch.cuda.synchronize()
            finally:
                active = False
        assert observed and len(responses) == batch
        assert all(len(response.outputs[0].token_ids) == 32 for response in responses)
        profiler.export_chrome_trace(str(root / f"batch-{batch}.trace.json"))
        records = [
            {"method": method, "input_shape": x, "input_dtype": xd, "weight_shape": w,
             "weight_dtype": wd, "quant_method": quant, "calls": calls}
            for (method, x, xd, w, wd, quant), calls in observed.items()
        ]
        (root / f"batch-{batch}.observed.json").write_text(json.dumps(records, indent=2) + "\n")
        print(f"CAPTURE batch={batch} {records}", flush=True)


if __name__ == "__main__":
    main()
