# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Validate counterfactual pairs and summarize timed trials and profiler captures."""

import argparse
import csv
import gzip
import json
from bisect import bisect_left
from collections import defaultdict
from datetime import datetime
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from statistics import median

import regex as re

summary_path = Path(__file__).with_name("summarize-phase1.py")
spec = spec_from_file_location("phase1_summary", summary_path)
phase1_summary = module_from_spec(spec)
spec.loader.exec_module(phase1_summary)

STEP = re.compile(r"execute_\d+_context_(\d+).*?_generation_(\d+)")


def read_trials(directory):
    trials = [
        json.loads(line)
        for line in (directory / "trials.jsonl").read_text().splitlines()
    ]
    started = (directory / "start-time.txt").read_text().strip()
    timezone = datetime.fromisoformat(started).tzinfo
    with (directory / "gpu-samples.csv").open(newline="") as source:
        samples = [
            (
                datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f")
                .replace(tzinfo=timezone)
                .timestamp(),
                int(row[1]),
            )
            for row in list(csv.reader(source))[1:]
            if len(row) == 6 and row[1].strip().isdigit()
        ]
    for trial in trials:
        start = trial["start_epoch_s"]
        end = start + trial["duration_s"]
        trial["gpu_peak_mib"] = max(
            (memory for epoch, memory in samples if start <= epoch <= end), default=None
        )
    return trials


def verify_pair(long, short, *, same_inputs=False):
    def fixed(response):
        return response["arrival_s"], response["output_tokens"]

    a, b = long["responses"], short["responses"]
    if len(a) != len(b) or long["seed"] != short["seed"]:
        raise ValueError("Unmatched pair")
    if same_inputs and long["trace_sha256"] != short["trace_sha256"]:
        raise ValueError("Baseline and candidate replay hashes differ")
    for index, (before, after) in enumerate(zip(a, b, strict=True)):
        if fixed(before) != fixed(after):
            raise ValueError(f"Arrival or output budget changed at {index}")
        if same_inputs or index % 3:
            if before["input_sha256"] != after["input_sha256"]:
                raise ValueError(f"Uncontrolled input at {index}")
        elif (before["input_tokens"], after["input_tokens"]) != (1536, 64):
            raise ValueError("Unexpected companion prompt lengths")


def trial_summary(trial):
    rows = trial["responses"]
    latencies = phase1_summary.latencies
    results = {
        "all": latencies(rows),
        "short": latencies([r for i, r in enumerate(rows) if i % 3]),
        "companion": latencies([r for i, r in enumerate(rows) if i % 3 == 0]),
        "output_tok_s": sum(row["output_tokens"] for row in rows) / trial["duration_s"],
        "request_s": len(rows) / trial["duration_s"],
        "launch_delay_ms": phase1_summary.quantiles(
            [r["sent_s"] - r["arrival_s"] for r in rows]
        ),
        "short_queue_ms": phase1_summary.quantiles(
            [
                r["server_metrics"]["queue_time_ms"]
                for i, r in enumerate(rows)
                if i % 3 and r["server_metrics"]["queue_time_ms"] is not None
            ],
            scale=1,
        ),
        "preemptions": trial["counters"].get("vllm:num_preemptions_total"),
        "gpu_peak_mib": trial["gpu_peak_mib"],
    }
    return results


def compare(a, b):
    first, second = trial_summary(a), trial_summary(b)
    return {
        "seed": a["seed"],
        "short_itl_p95_change_pct": 100
        * (second["short"]["itl_ms"]["p95"] / first["short"]["itl_ms"]["p95"] - 1),
        "short_ttft_p95_delta_ms": (
            second["short"]["ttft_ms"]["p95"] - first["short"]["ttft_ms"]["p95"]
        ),
        "companion_ttft_p95_change_pct": 100
        * (
            second["companion"]["ttft_ms"]["p95"] / first["companion"]["ttft_ms"]["p95"]
            - 1
        ),
        "output_tps_change_pct": 100
        * (second["output_tok_s"] / first["output_tok_s"] - 1),
        "identical_short_outputs": sum(
            x["output_sha256"] == y["output_sha256"]
            for i, (x, y) in enumerate(zip(a["responses"], b["responses"], strict=True))
            if i % 3
        ),
        "identical_outputs": sum(
            x["output_sha256"] == y["output_sha256"]
            for x, y in zip(a["responses"], b["responses"], strict=True)
        ),
        "first_divergences": {
            str(i): next(
                j
                for j, (left, right) in enumerate(
                    zip(x["token_ids"], y["token_ids"], strict=True)
                )
                if left != right
            )
            for i, (x, y) in enumerate(zip(a["responses"], b["responses"], strict=True))
            if x["input_sha256"] == y["input_sha256"]
            and x["output_sha256"] != y["output_sha256"]
        },
        "first": first,
        "second": second,
    }


def aggregate(rows):
    return {
        key: median(row[key] for row in rows)
        for key in rows[0]
        if key.endswith(("_pct", "_delta_ms"))
    }


def summarize_pairs(directory):
    by_seed = defaultdict(dict)
    for row in read_trials(directory):
        by_seed[row["seed"]][row["condition"]] = row
    if len(by_seed) != 6 or any(len(group) != 2 for group in by_seed.values()):
        raise ValueError("Incomplete Phase 2 discovery matrix")
    rows = []
    for group in by_seed.values():
        verify_pair(group["long"], group["shortened"])
        rows.append(compare(group["shortened"], group["long"]))
    return {
        "median": aggregate(rows),
        "positive_itl_pairs": sum(row["short_itl_p95_change_pct"] > 0 for row in rows),
        "pairs": rows,
    }


def summarize_candidate(baseline_dir, candidate_dir):
    baseline = {
        row["seed"]: row
        for row in read_trials(baseline_dir)
        if row["condition"] == "long"
    }
    rows = []
    candidates = read_trials(candidate_dir)
    if len(candidates) != 6 or {row["seed"] for row in candidates} != baseline.keys():
        raise ValueError("Expected the same six discovery seeds")
    for candidate in candidates:
        base = baseline[candidate["seed"]]
        verify_pair(base, candidate, same_inputs=True)
        rows.append(compare(base, candidate))
    return {
        "median": aggregate(rows),
        "improved_itl_pairs": sum(row["short_itl_p95_change_pct"] < 0 for row in rows),
        "pairs": rows,
    }


def summarize_confirmation(baseline_dirs, candidate_dirs):
    def by_trial(directories):
        return {
            (row["seed"], row["condition"]): row
            for directory in directories
            for row in read_trials(directory)
        }

    baseline = by_trial(baseline_dirs)
    candidate = by_trial(candidate_dirs)
    if baseline.keys() != candidate.keys() or len(baseline) != 14:
        raise ValueError("Incomplete or unmatched confirmation matrix")
    groups = defaultdict(list)
    for key, base in baseline.items():
        tested = candidate[key]
        verify_pair(base, tested, same_inputs=True)
        groups[key[1]].append(compare(base, tested))
    if {name: len(rows) for name, rows in groups.items()} != {
        "long": 6,
        "mixed-1.5": 2,
        "mixed-4": 2,
        "pure-prefill": 2,
        "pure-decode": 2,
    }:
        raise ValueError("Unexpected confirmation workload counts")
    return {
        name: {
            "median": aggregate(rows),
            "improved_itl_pairs": sum(
                row["short_itl_p95_change_pct"] < 0 for row in rows
            ),
            "pairs": rows,
        }
        for name, rows in groups.items()
    }


def union(intervals):
    merged = []
    for left, right in sorted(intervals):
        if merged and left <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(right, merged[-1][1]))
        else:
            merged.append((left, right))
    return merged


def span(intervals):
    return sum(right - left for left, right in intervals)


def summarize_trace(path, trial):
    with gzip.open(path, "rt") as source:
        profile = json.load(source)
    origin = profile["baseTimeNanoseconds"] / 1000
    events = [e for e in profile["traceEvents"] if e.get("ph") == "X" and "dur" in e]
    kernels = [e for e in events if e.get("cat") == "kernel"]
    runtime = [e for e in events if e.get("cat") == "cuda_runtime"]
    steps = defaultdict(list)
    kernels_by_correlation = defaultdict(list)
    for kernel in kernels:
        correlation = kernel.get("args", {}).get("correlation")
        if correlation is not None:
            kernels_by_correlation[correlation].append(
                (kernel["ts"], kernel["ts"] + kernel["dur"])
            )
    launches_by_thread = defaultdict(list)
    for launch in runtime:
        correlation = launch.get("args", {}).get("correlation")
        if correlation in kernels_by_correlation:
            launches_by_thread[launch["pid"], launch["tid"]].append(
                (launch["ts"], correlation)
            )
    for launches in launches_by_thread.values():
        launches.sort()
    gpu_steps = defaultdict(list)
    mixed_intervals = []
    for event in events:
        if event.get("cat") != "user_annotation":
            continue
        match = STEP.search(event.get("name", ""))
        if not match:
            continue
        context, generation = map(int, match.groups())
        bucket = (
            "mixed" if context and generation else "prefill" if context else "decode"
        )
        steps[bucket].append(event["dur"])
        launches = launches_by_thread[event["pid"], event["tid"]]
        left = bisect_left(launches, (event["ts"], -1))
        right = bisect_left(launches, (event["ts"] + event["dur"], -1))
        intervals = union(
            interval
            for _, correlation in launches[left:right]
            for interval in kernels_by_correlation[correlation]
        )
        if intervals:
            gpu_steps[bucket].append(span(intervals))
            if bucket == "mixed":
                mixed_intervals.extend(intervals)
    if not kernels or not steps:
        raise ValueError(f"No CUDA kernels or annotated steps in {path.name}")
    gpu_union = union((k["ts"], k["ts"] + k["dur"]) for k in kernels)
    mixed_gpu = union(
        (left + origin, right + origin) for left, right in mixed_intervals
    )
    coverage_start = origin + gpu_union[0][0]
    coverage_end = origin + gpu_union[-1][1]
    gaps = []
    for index, row in enumerate(trial["responses"]):
        if index % 3 == 0:
            continue
        sent = (trial["start_epoch_s"] + row["sent_s"]) * 1e6
        for a, b in zip(row["chunk_times_s"], row["chunk_times_s"][1:]):
            start, end = sent + a * 1e6, sent + b * 1e6
            if coverage_start <= start < end <= coverage_end:
                overlap = sum(
                    max(0, min(end, right) - max(start, left))
                    for left, right in mixed_gpu
                )
                gaps.append((end - start, overlap))
    families = defaultdict(float)
    for event in kernels:
        name = event["name"].lower()
        family = next(
            (
                key
                for key, part in (
                    ("marlin", "marlin"),
                    ("attention", "flash"),
                    ("cutlass", "cutlass"),
                    ("cublas", "gemvx"),
                    ("sampling", "sampling"),
                    ("triton", "triton"),
                )
                if part in name
            ),
            "other",
        )
        families[family] += event["dur"]
    return {
        "file": path.name,
        "gpu_kernel_count": len(kernels),
        "gpu_busy_ms": span(gpu_union) / 1000,
        "gpu_span_ms": (gpu_union[-1][1] - gpu_union[0][0]) / 1000,
        "kernel_sum_ms_by_name_family": {k: v / 1000 for k, v in families.items()},
        "cuda_runtime_calls": len(runtime),
        "cuda_sync_calls": sum("Synchronize" in e["name"] for e in runtime),
        "cuda_launch_api_us": phase1_summary.quantiles(
            [e["dur"] for e in runtime if "launch" in e["name"].lower()], scale=1
        ),
        "steps": {
            key: {
                "count": len(values),
                "cpu_ms": phase1_summary.quantiles(values, 0.001),
                "gpu_busy_ms": phase1_summary.quantiles(gpu_steps[key], 0.001),
                "gpu_attributed_steps": len(gpu_steps[key]),
            }
            for key, values in steps.items()
        },
        "mixed_gpu_intervals": len(mixed_gpu),
        "fully_observed_short_gaps": len(gaps),
        "short_gaps_ge_50ms": sum(gap >= 50_000 for gap, _ in gaps),
        "short_gaps_ge_50ms_with_mixed_gpu": sum(
            gap >= 50_000 and overlap > 0 for gap, overlap in gaps
        ),
        "short_gaps_ge_50ms_mixed_gpu_share": (
            sum(overlap for gap, overlap in gaps if gap >= 50_000)
            / sum(gap for gap, _ in gaps if gap >= 50_000)
            if any(gap >= 50_000 for gap, _ in gaps)
            else None
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("pairs", "profile", "candidate", "confirm"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("candidate", type=Path, nargs="?")
    parser.add_argument("second_baseline", type=Path, nargs="?")
    parser.add_argument("second_candidate", type=Path, nargs="?")
    args = parser.parse_args()
    if args.mode == "pairs":
        result = summarize_pairs(args.directory)
    elif args.mode == "candidate":
        result = summarize_candidate(args.directory, args.candidate)
    elif args.mode == "confirm":
        result = summarize_confirmation(
            (args.directory, args.second_baseline),
            (args.candidate, args.second_candidate),
        )
    else:
        result = {}
        for trial in read_trials(args.directory):
            files = list(
                (args.directory / "traces").rglob(f"*{trial['label']}*.json.gz")
            )
            if len(files) != 1:
                raise ValueError(
                    f"Expected one worker trace for {trial['label']}: {files}"
                )
            result[trial["label"]] = summarize_trace(files[0], trial)
    print(json.dumps(result, indent=2))
