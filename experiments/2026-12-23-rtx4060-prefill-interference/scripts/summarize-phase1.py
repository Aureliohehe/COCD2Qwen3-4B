# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Summarize measured trials and align whole-device telemetry to client time."""

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, median


def quantiles(values, scale=1000):
    if not values:
        return None
    ordered = sorted(values)
    result = {}
    for p in (50, 95, 99):
        rank = (len(ordered) - 1) * p / 100
        low, high = math.floor(rank), math.ceil(rank)
        value = ordered[low] + (ordered[high] - ordered[low]) * (rank - low)
        result[f"p{p}"] = round(scale * value, 3)
    return result


def latencies(responses):
    results = defaultdict(list)
    for row in responses:
        stamps = row["chunk_times_s"]
        results["ttft_ms"].append(stamps[0])
        results["e2e_ms"].append(stamps[-1])
        if row["output_tokens"] > 1:
            results["tpot_ms"].append(
                (stamps[-1] - stamps[0]) / (row["output_tokens"] - 1)
            )
        results["itl_ms"].extend(b - a for a, b in zip(stamps, stamps[1:]))
    return {metric: quantiles(values) for metric, values in results.items()}


def summarize(directory):
    rows = [
        json.loads(line)
        for line in (directory / "trials.jsonl").read_text().splitlines()
    ]
    if len(rows) != 27 or len({(r["case"], r["round"]) for r in rows}) != 27:
        raise ValueError("Expected all 27 distinct benchmark trials")
    started = (directory / "start-time.txt").read_text().strip()
    timezone = datetime.fromisoformat(started).tzinfo
    with (directory / "gpu-samples.csv").open(newline="") as source:
        gpu = [
            {
                "epoch": (
                    datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f")
                    .replace(tzinfo=timezone)
                    .timestamp()
                ),
                "used_mib": int(row[1]),
                "util_pct": int(row[2]),
                "temperature_c": int(row[3]),
            }
            for row in list(csv.reader(source))[1:]
            if len(row) == 6 and all(row[idx].strip().isdigit() for idx in (1, 2, 3))
        ]

    cases = defaultdict(list)
    for trial in rows:
        responses = trial["responses"]
        if len(responses) != 24:
            raise ValueError("Expected 24 successful requests per trial")
        queue_count = trial["counters"].get("vllm:request_queue_time_seconds_count")
        queue_sum = trial["counters"].get("vllm:request_queue_time_seconds_sum")
        if queue_count == len(responses) and queue_sum is not None:
            trial["server_mean_queue_ms"] = 1000 * queue_sum / queue_count
        duration = trial["duration_s"]
        t0 = trial["start_epoch_s"]
        samples = [sample for sample in gpu if t0 <= sample["epoch"] <= t0 + duration]
        if not samples:
            raise ValueError(
                f"No GPU telemetry in trial {trial['case']} / {trial['round']}"
            )
        trial.update(
            output_tok_s=sum(r["output_tokens"] for r in responses) / duration,
            request_s=len(responses) / duration,
            gpu_samples=len(samples),
            gpu_peak_mib=max(r["used_mib"] for r in samples),
            gpu_mean_util_pct=mean(r["util_pct"] for r in samples),
            gpu_peak_temp_c=max(r["temperature_c"] for r in samples),
            **latencies(responses),
        )
        cases[trial["case"]].append(trial)

    summary = {}
    for name, trials in sorted(cases.items()):
        responses = [response for trial in trials for response in trial["responses"]]
        result = {
            "requests": len(responses),
            "output_tok_s_rounds": [round(t["output_tok_s"], 3) for t in trials],
            "output_tok_s": round(median(t["output_tok_s"] for t in trials), 3),
            "request_s": round(median(t["request_s"] for t in trials), 3),
            "gpu_peak_mib": max(t["gpu_peak_mib"] for t in trials),
            "gpu_util_pct": round(median(t["gpu_mean_util_pct"] for t in trials), 3),
            "gpu_peak_temp_c": max(t["gpu_peak_temp_c"] for t in trials),
            "multi_token_chunks": sum(
                size > 1 for row in responses for size in row["chunk_sizes"]
            ),
            "preemptions": sum(
                t["counters"].get("vllm:num_preemptions_total", 0) for t in trials
            )
            if all("vllm:num_preemptions_total" in t["counters"] for t in trials)
            else None,
            **latencies(responses),
        }
        if name.startswith("mixed"):
            result["by_input_length"] = {
                str(length): {
                    "requests": len(group),
                    **latencies(group),
                }
                for length in sorted({r["input_tokens"] for r in responses})
                if (group := [r for r in responses if r["input_tokens"] == length])
            }
        summary[name] = result

    comparisons = [
        ("decode-128-c1", "decode-128-c4"),
        ("decode-128-c1", "decode-128-c8"),
        ("prefill-1024-c1", "prefill-1024-c4"),
    ]
    agreement = {}
    for first, second in comparisons:
        one, other = (
            {
                r["input_sha256"]: r["output_sha256"]
                for t in cases[name]
                for r in t["responses"]
            }
            for name in (first, second)
        )
        if one.keys() != other.keys():
            raise ValueError(f"Prompt sets differ: {first}, {second}")
        agreement[f"{first}:{second}"] = {
            "matched": sum(one[key] == other[key] for key in one),
            "compared": len(one),
        }
    return {
        "cases": summary,
        "token_sequence_agreement": agreement,
        "trial_count": len(rows),
        "trials": [
            {key: value for key, value in trial.items() if key != "responses"}
            for trial in rows
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.raw), indent=2))
