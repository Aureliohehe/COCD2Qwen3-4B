import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from statistics import mean, median

BUDGETS = (1024, 512)
RATES = (1.5, 3.0)
LIMITS = {"short": (24, 0.300, 0.045), "long": (96, 1.500, 0.075)}
FOCUS_RATE = 3.0
MIN_SHORT_GAIN = 0.05
MIN_SHORT_WINS = 5
MAX_LONG_LOSS = 0.05


def metrics(run, request_class):
    length, ttft_limit, itl_limit = LIMITS[request_class]
    responses = [r for r in run["responses"] if r["tokens"] == length]
    average_itls = [mean(r["itl"]) for r in responses]
    misses = {"ttft_only": 0, "itl_only": 0, "both": 0}
    for response, itl in zip(responses, average_itls, strict=True):
        ttft_missed = response["ttft"] > ttft_limit
        itl_missed = itl > itl_limit
        if ttft_missed and itl_missed:
            misses["both"] += 1
        elif ttft_missed:
            misses["ttft_only"] += 1
        elif itl_missed:
            misses["itl_only"] += 1
    counts = run[request_class]
    if len(responses) != counts["requests"] or (
        len(responses) - sum(misses.values()) != counts["slo_met"]
    ):
        raise ValueError(f"Inconsistent SLO counts: {request_class}")
    result = {
        "offered": counts["requests"],
        "slo_met": counts["slo_met"],
        "attainment": counts["slo_met"] / counts["requests"],
        "goodput_rps": counts["goodput_rps"],
        "ttft_p95_ms": counts["ttft_p95_ms"],
        "mean_itl_ms": 1000 * mean(average_itls),
        "request_mean_itl_p95_ms": 1000 * sorted(average_itls)[math.ceil(0.95 * len(responses)) - 1],
    }
    result.update({f"miss_{label}": count for label, count in misses.items()})
    return {f"{request_class}_{key}": value for key, value in result.items()}


def read_trials(data):
    trials = {}
    for block in (1, 2):
        for budget in BUDGETS:
            folder = data / f"block-{block}" / str(budget)
            if not (folder / "complete").is_file():
                raise ValueError(f"Incomplete service run: {folder}")
            if (folder / "kv-tokens.txt").read_text().strip() != "14848":
                raise ValueError(f"Unexpected KV capacity: {folder}")
            with gzip.open(folder / "results.json.gz", "rt", encoding="utf-8") as source:
                runs = json.load(source)
            for run in runs:
                rate, seed = run["offer_rps"], run["round"]
                key = (block, rate, seed, budget)
                expected = round(24 * rate)
                if (
                    key in trials
                    or run["budget"] != budget
                    or run["window_s"] != 24
                    or run["int8_pct"] != 100
                    or len(run["responses"]) != expected
                ):
                    raise ValueError(f"Unexpected trial data: {key}")
                trials[key] = {
                    "block": block,
                    "rate_rps": rate,
                    "seed_index": seed,
                    "budget": budget,
                    "trace_sha256": run["trace_sha256"],
                    "completed": expected,
                    "output_tps": run["output_tps"],
                    "preemptions": run["preemptions"],
                    "mean_queue_ms": run["mean_queue_ms"],
                    "waiting_peak": run["waiting_peak"],
                    "kv_peak_pct": run["kv_peak_pct"],
                    **metrics(run, "short"),
                    **metrics(run, "long"),
                }
    expected_keys = {
        (block, rate, seed, budget)
        for block in (1, 2)
        for rate in RATES
        for seed in range(301 + (block - 1) * 3, 304 + (block - 1) * 3)
        for budget in BUDGETS
    }
    if set(trials) != expected_keys:
        raise ValueError("Unexpected set of replay trials")
    return trials


def compare(trials):
    pairs = []
    used_traces = set()
    for (block, rate, seed, budget), baseline in sorted(trials.items()):
        if budget != 1024:
            continue
        candidate = trials[(block, rate, seed, 512)]
        digest = baseline["trace_sha256"]
        if digest != candidate["trace_sha256"] or digest in used_traces:
            raise ValueError(f"Unexpected replay trajectory: {rate}, {seed}")
        used_traces.add(digest)
        pairs.append({
            "block": block,
            "rate_rps": rate,
            "seed_index": seed,
            "trace_sha256": digest,
            **{
                f"delta_{metric}": candidate[metric] - baseline[metric]
                for metric in (
                    "short_goodput_rps", "long_goodput_rps", "short_slo_met", "long_slo_met",
                    "short_ttft_p95_ms", "short_mean_itl_ms", "short_request_mean_itl_p95_ms",
                    "long_ttft_p95_ms", "long_mean_itl_ms", "preemptions", "mean_queue_ms",
                    "output_tps",
                )
            },
        })
    return pairs


def report(trials, pairs):
    rates = {}
    for rate in RATES:
        selected = [r for r in pairs if r["rate_rps"] == rate]
        metric = "delta_short_goodput_rps"
        long_delta = median(r["delta_long_goodput_rps"] for r in selected)
        rates[rate] = {
            "paired_medians": {
                key: median(row[key] for row in selected)
                for key in selected[0] if key.startswith("delta_")
            },
            "short_goodput_wins": sum(row[metric] > 0 for row in selected),
            "long_goodput_guardrail_met": long_delta >= -MAX_LONG_LOSS,
        }
        for budget in BUDGETS:
            runs = [
                row for (_, actual_rate, _, actual_budget), row in trials.items()
                if actual_rate == rate and actual_budget == budget
            ]
            rates[rate][str(budget)] = {
                "median": {
                    key: median(r[key] for r in runs)
                    for key in runs[0]
                    if key.endswith(("_ms", "_rps", "_tps")) and key not in ("rate_rps",)
                },
                "sum": {
                    key: sum(r[key] for r in runs)
                    for key in runs[0] if key.endswith(("_slo_met", "_offered"))
                    or "_miss_" in key or key == "preemptions"
                },
            }
    focus = rates[FOCUS_RATE]
    return {
        "trials": len(trials),
        "completed_requests": sum(r["completed"] for r in trials.values()),
        "primary_gate_met": (
            focus["paired_medians"]["delta_short_goodput_rps"] >= MIN_SHORT_GAIN
            and focus["short_goodput_wins"] >= MIN_SHORT_WINS
            and all(result["long_goodput_guardrail_met"] for result in rates.values())
        ),
        "rates": rates,
    }


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    trials = read_trials(args.data)
    pairs = compare(trials)
    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "rounds.csv", [row for _, row in sorted(trials.items())])
    write_csv(args.output / "paired.csv", pairs)
    summary = report(trials, pairs)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
