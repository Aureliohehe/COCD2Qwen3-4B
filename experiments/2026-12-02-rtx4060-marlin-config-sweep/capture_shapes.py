import ctypes
import sys
from pathlib import Path

from vllm import LLM, SamplingParams


def main():
    model, directory = sys.argv[1:3]
    root = Path(directory)
    hook = ctypes.CDLL(str(root / "dispatch_probe.so"))
    hook.marlin_probe_set.argtypes = [ctypes.c_int] * 4
    hook.marlin_probe_calls.restype = ctypes.c_long
    engine = LLM(
        model=model,
        max_model_len=4096,
        max_num_seqs=2,
        gpu_memory_utilization=0.65,
        enforce_eager=True,
        enable_prefix_caching=False,
    )
    params = SamplingParams(temperature=0, max_tokens=5, ignore_eos=True)
    for batch in (1, 2):
        print(f"MARLIN_BATCH_BEGIN,{batch}", file=sys.stderr, flush=True)
        hook.marlin_probe_set(-1, -1, -1, 1)
        try:
            rows = engine.generate(
                [{"prompt_token_ids": [123 + index] * 512} for index in range(batch)],
                params, use_tqdm=False,
            )
        finally:
            calls = hook.marlin_probe_calls()
            hook.marlin_probe_set(-1, -1, -1, 0)
        assert calls > 0 and len(rows) == batch
        print(f"MARLIN_BATCH_END,{batch},{calls}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
