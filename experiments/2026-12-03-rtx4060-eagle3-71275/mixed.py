"""Replay mixed workloads with a measured-acceptance EAGLE-3 switch."""

import argparse
import json
import time
from pathlib import Path

from vllm import SamplingParams

from benchmark import create_llm, measure, prompts

BATCH_SIZE = 4
DRAFT_LENGTH = 3
MIN_ACCEPTANCE_LENGTH = 1.5
OFF_WAVES = 2
TRACES = {
    "blocks": ("english",) * 4 + ("chinese",) * 4 + ("english",) * 4 + ("chinese",) * 4,
    "alternating": ("english", "chinese") * 6,
}


def replay(llm, scheduler, inputs, params, trace, policy, trial):
    enabled = policy in ("always", "adaptive")
    waves_until_probe = 0
    rows = []
    occurrences = dict.fromkeys(inputs, 0)
    trace_start = time.perf_counter()
    for workload in trace:
        control_start = time.perf_counter()
        probe = policy == "adaptive" and not enabled and waves_until_probe == 0
        k = DRAFT_LENGTH if enabled or probe else 0
        if scheduler is not None:
            scheduler.dynamic_sd_lookup[1:] = [k] * (
                len(scheduler.dynamic_sd_lookup) - 1
            )
        start = BATCH_SIZE * ((trial + occurrences[workload]) % 2)
        batch = inputs[workload][start : start + BATCH_SIZE]
        occurrences[workload] += 1
        control_s = time.perf_counter() - control_start

        wave = measure(llm, batch, params, BATCH_SIZE, workload)
        counters = wave["counters"]
        drafts = counters["num_drafts"]
        if bool(drafts) != bool(k):
            raise RuntimeError(
                f"Expected drafting iff K is positive: K={k}, {counters}"
            )
        acceptance_length = (
            1 + counters["num_accepted_tokens"] / drafts if drafts else None
        )

        control_start = time.perf_counter()
        if policy == "adaptive":
            if acceptance_length is None:
                waves_until_probe -= 1
            else:
                enabled = acceptance_length >= MIN_ACCEPTANCE_LENGTH
                waves_until_probe = 0 if enabled else OFF_WAVES
        control_s += time.perf_counter() - control_start
        rows.append(
            {
                "workload": workload,
                "k": k,
                "probe": probe,
                "controller_s": control_s,
                "acceptance_length": acceptance_length,
                **wave,
            }
        )
    return {"wall_s": time.perf_counter() - trace_start, "waves": rows}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("output", type=Path)
    parser.add_argument("--draft")
    parser.add_argument("--rounds", type=int, default=2)
    args = parser.parse_args()
    speculation = None
    if args.draft:
        speculation = {
            "method": "eagle3",
            "model": args.draft,
            "num_speculative_tokens": DRAFT_LENGTH,
            "num_speculative_tokens_per_batch_size": [(1, 8, DRAFT_LENGTH)],
        }
    llm = create_llm(args.model, speculation)
    scheduler = llm.llm_engine.engine_core.engine_core.scheduler if args.draft else None
    if scheduler is not None and scheduler.dynamic_sd_lookup is None:
        raise RuntimeError("Dynamic speculative scheduling is required")
    inputs = {
        workload: prompts(llm.get_tokenizer(), workload)
        for workload in ("english", "chinese")
    }
    params = SamplingParams(temperature=0, max_tokens=64, ignore_eos=True)
    for k in (DRAFT_LENGTH, 0) if scheduler is not None else (0,):
        if scheduler is not None:
            scheduler.dynamic_sd_lookup[1:] = [k] * (
                len(scheduler.dynamic_sd_lookup) - 1
            )
        for batch in inputs.values():
            llm.generate(batch[:BATCH_SIZE], params, use_tqdm=False)

    policies = ("always", "adaptive", "loaded_k0") if args.draft else ("baseline",)
    results = []
    for trial in range(args.rounds):
        for name, trace in TRACES.items():
            # Rotate first-run policy without changing request order within the trace.
            offset = trial % len(policies)
            for policy in policies[offset:] + policies[:offset]:
                row = replay(llm, scheduler, inputs, params, trace, policy, trial)
                results.append({"trace": name, "policy": policy, "trial": trial, **row})
                args.output.write_text(json.dumps(results, indent=2) + "\n")
                print(name, policy, trial, round(row["wall_s"], 3), flush=True)


if __name__ == "__main__":
    main()
