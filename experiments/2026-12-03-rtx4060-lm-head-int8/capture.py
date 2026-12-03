import argparse
from functools import wraps
from pathlib import Path

import torch
from safetensors.torch import save_file

from vllm import LLM, SamplingParams
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

PROMPTS = (
    "Explain why the sky changes color at sunset.",
    "把一个关于纸船的故事续写两句话。",
    "Write a Python function that counts words in a sentence.",
    "Solve 17 * 38 step by step.",
    "List three reasons to set a database index.",
    "Translate to English: Le train part à neuf heures.",
    "Describe how to make tea in one paragraph.",
    "Compare two ways to find the median of a list.",
    "Explain a simple approach to debugging a race condition.",
    "用两个例子解释什么是质数。",
    "Write a short email to reschedule a meeting.",
    "If a rectangle is 9 by 13, what is its perimeter?",
    "Describe how trees transport water from their roots.",
    "Translate to Spanish: The library is closed today.",
    "Give an example of a queue used in daily life.",
    "Explain why folding a map helps a traveler.",
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    current = []

    def hook(original):
        @wraps(original)
        def capture(self, hidden_states, *args, **kwargs):
            current.append(hidden_states.detach().clone())
            return original(self, hidden_states, *args, **kwargs)

        return capture

    engine = LLM(
        model=args.model,
        max_model_len=1024,
        max_num_seqs=8,
        gpu_memory_utilization=0.64,
        enable_prefix_caching=False,
        enforce_eager=True,
        attention_config={"backend": "FLASH_ATTN"},
    )
    Qwen3ForCausalLM.compute_logits = hook(Qwen3ForCausalLM.compute_logits)
    params = SamplingParams(temperature=0, max_tokens=24, ignore_eos=True)
    captures = {}
    for batch in (1, 2, 4, 8):
        for group in range(2):
            prompts = PROMPTS[group * 8 : group * 8 + batch]
            current.clear()
            responses = engine.generate(list(prompts), params, use_tqdm=False)
            assert len(responses) == batch
            assert all(
                len(response.outputs[0].token_ids) == 24 for response in responses
            )
            assert len(current) == 24
            # The first projection consumes prefill activations.
            captures[f"batch-{batch}-group-{group}"] = torch.stack(current[1:]).cpu()
            assert captures[f"batch-{batch}-group-{group}"].shape == (23, batch, 2560)
        print(f"CAPTURE batch={batch} hidden_rows={46 * batch}", flush=True)
    save_file(captures, str(args.out))


if __name__ == "__main__":
    main()
