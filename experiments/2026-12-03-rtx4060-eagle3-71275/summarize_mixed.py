"""Compare matched mixed-workload traces and report controller decisions."""

import argparse
import json
from itertools import groupby
from pathlib import Path
from statistics import median

from summarize import summarize


def total_tokens(waves):
    return sum(len(req["tokens"]) for wave in waves for req in wave["requests"])


def compare(results):
    baseline = {
        (row["trace"], row["trial"]): row
        for row in results
        if row["policy"] == "baseline"
    }
    summary = []
    groups = groupby(
        sorted(results, key=lambda row: (row["trace"], row["policy"])),
        key=lambda row: (row["trace"], row["policy"]),
    )
    for (trace, policy), group in groups:
        trials = list(group)
        wave_rows = [wave for trial in trials for wave in trial["waves"]]
        ratios = []
        sequence_matches = 0
        for trial in trials:
            base = baseline[trace, trial["trial"]]
            if total_tokens(trial["waves"]) != total_tokens(base["waves"]):
                raise ValueError("Replay generated different token counts")
            ratios.append(base["wall_s"] / trial["wall_s"])
            for control, candidate in zip(base["waves"], trial["waves"], strict=True):
                if control["workload"] != candidate["workload"]:
                    raise ValueError("Replay workload order changed")
                sequence_matches += sum(
                    left["tokens"] == right["tokens"]
                    for left, right in zip(
                        control["requests"], candidate["requests"], strict=True
                    )
                )
        by_workload = {}
        for workload in ("english", "chinese"):
            waves = [wave for wave in wave_rows if wave["workload"] == workload]
            result = summarize(waves)
            by_workload[workload] = {
                "tpot_p50_ms": result["tpot_p50_ms"],
                "ttft_p50_ms": result["ttft_p50_ms"],
                "preemptions": result["preemptions"],
                "draft_waves": sum(wave["k"] > 0 for wave in waves),
                "probe_waves": sum(wave["probe"] for wave in waves),
                "total_waves": len(waves),
            }
        summary.append(
            {
                "trace": trace,
                "policy": policy,
                "throughput_tok_s": median(
                    total_tokens(row["waves"]) / row["wall_s"] for row in trials
                ),
                "paired_throughput_ratio": median(ratios),
                "paired_throughput_ratio_range": [min(ratios), max(ratios)],
                "controller_p50_us": 1e6
                * median(wave["controller_s"] for wave in wave_rows),
                "switches": sum(
                    before["k"] != after["k"]
                    for trial in trials
                    for before, after in zip(trial["waves"], trial["waves"][1:])
                ),
                "requests": sum(len(wave["requests"]) for wave in wave_rows),
                "identical_greedy_outputs": sequence_matches,
                "workloads": by_workload,
            }
        )
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("eagle3", type=Path)
    args = parser.parse_args()
    rows = json.loads(args.baseline.read_text()) + json.loads(args.eagle3.read_text())
    print(json.dumps(compare(rows), indent=2))


if __name__ == "__main__":
    main()
