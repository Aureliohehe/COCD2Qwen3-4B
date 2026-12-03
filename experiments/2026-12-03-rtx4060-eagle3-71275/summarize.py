"""Summarize repeated fixed-batch runs, keeping each trial as one sample."""

import argparse
import json
from pathlib import Path
from statistics import median


def load(path):
    result = {}
    for row in json.loads(path.read_text())["rows"]:
        key = row["workload"], row["batch"]
        result.setdefault(key, {})[row["trial"]] = row
    return result


def summarize(rows):
    throughput = [
        sum(len(req["tokens"]) for req in row["requests"]) / row["elapsed_s"]
        for row in rows
    ]
    requests = [request for row in rows for request in row["requests"]]
    counts = {
        name: sum(row["counters"][name] for row in rows) for name in rows[0]["counters"]
    }
    drafts = counts["num_drafts"]
    proposed = counts["num_draft_tokens"]
    accepted = counts["num_accepted_tokens"]
    return {
        "output_tok_s": median(throughput),
        "output_tok_s_range": [min(throughput), max(throughput)],
        "tpot_p50_ms": median(
            req["tpot_ms"] for req in requests if req["tpot_ms"] is not None
        ),
        "ttft_p50_ms": median(req["ttft_ms"] for req in requests),
        "requests": len(requests),
        "preemptions": sum(req["preemptions"] for req in requests),
        "json_parseable": sum(req["json"] is not None for req in requests),
        "acceptance_length": 1 + accepted / drafts if drafts else None,
        "acceptance_rate": accepted / proposed if proposed else None,
        **counts,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline", type=Path)
    parser.add_argument("eagle3", type=Path)
    args = parser.parse_args()
    baseline = load(args.baseline)
    eagle3 = load(args.eagle3)
    if baseline.keys() != eagle3.keys():
        raise ValueError("Workload or batch mismatch")
    result = []
    for (workload, batch), base_trials in baseline.items():
        eagle_trials = eagle3[workload, batch]
        if base_trials.keys() != eagle_trials.keys():
            raise ValueError("Trial mismatch")
        base = summarize(list(base_trials.values()))
        eagle = summarize(list(eagle_trials.values()))
        same_output = sum(
            base_req["tokens"] == eagle_req["tokens"]
            for trial, base_row in base_trials.items()
            for base_req, eagle_req in zip(
                base_row["requests"], eagle_trials[trial]["requests"], strict=True
            )
        )
        result.append(
            {
                "workload": workload,
                "batch": batch,
                "baseline": base,
                "eagle3": eagle,
                "throughput_ratio": eagle["output_tok_s"] / base["output_tok_s"],
                "identical_greedy_outputs": same_output,
            }
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
