import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

ARMS = ("fp16", "separate", "exact")
CLASSES = ("short", "long")
PHASES = ("discovery", "confirmation")
SLO = {"short": (0.3, 0.045, 24), "long": (1.5, 0.075, 96)}


def classify_slo(responses, request_class):
    ttft_limit, itl_limit, output_tokens = SLO[request_class]
    counts = {"ttft_only": 0, "itl_only": 0, "both": 0, "met": 0}
    for response in responses:
        if response["tokens"] != output_tokens:
            continue
        ttft_missed = response["ttft"] > ttft_limit
        itl_missed = mean(response["itl"]) > itl_limit
        if ttft_missed and itl_missed:
            counts["both"] += 1
        elif ttft_missed:
            counts["ttft_only"] += 1
        elif itl_missed:
            counts["itl_only"] += 1
        else:
            counts["met"] += 1
    return counts


def read_rows(root):
    rows = defaultdict(dict)
    for phase in PHASES:
        for group in (1, 2, 3):
            for arm in ARMS:
                directory = root / phase / f"group-{group}" / arm
                if not (directory / "complete").exists():
                    raise ValueError(f"Incomplete run: {directory}")
                capacity = int((directory / "kv-tokens.txt").read_text())
                with gzip.open(directory / "results.json.gz", "rt") as source:
                    runs = json.load(source)
                for row in runs:
                    window = row["window_s"]
                    rate = row["offer_rps"]
                    key = phase, window, rate, group
                    expected_count = round(window * rate)
                    if arm in rows[key] or len(row["responses"]) != expected_count:
                        raise ValueError(f"Invalid request count or duplicate run: {key} {arm}")
                    if row["int8_pct"] != (0 if arm == "fp16" else 100):
                        raise ValueError(f"Unexpected INT8 dispatch: {key} {arm}")
                    entry = {
                        "phase": phase,
                        "window_s": window,
                        "rate_rps": rate,
                        "group": group,
                        "trace_round_index": row["round"],
                        "trace_sha256": row["trace_sha256"],
                        "arm": arm,
                        "kv_tokens": capacity,
                        "completed": len(row["responses"]),
                        "offered": expected_count,
                        "completion_rate": len(row["responses"]) / expected_count,
                        "duration_s": row["duration_s"],
                    }
                    for key_name in ("output_tps", "preemptions", "mean_queue_ms",
                                     "waiting_peak", "kv_peak_pct", "int8_pct"):
                        entry[key_name] = row[key_name]
                    for request_class in CLASSES:
                        result = row[request_class]
                        outcomes = classify_slo(row["responses"], request_class)
                        if outcomes["met"] != result["slo_met"] or (
                            sum(outcomes.values()) != result["requests"]
                        ):
                            raise ValueError(f"SLO classification mismatch: {key} {arm}")
                        entry.update({
                            f"{request_class}_miss_{reason}": count
                            for reason, count in outcomes.items()
                            if reason != "met"
                        })
                        entry.update({f"{request_class}_{k}": v for k, v in result.items()})
                        entry[f"{request_class}_attainment"] = (
                            result["slo_met"] / result["requests"]
                        )
                    rows[key][arm] = entry
    low, high = map(float, (root / "confirmation-rates.txt").read_text().split())
    cases = {
        ("discovery", 24, rate) for rate in (1.5, 3, 4.5, 6)
    } | {("discovery", 8, 6), ("confirmation", 24, low), ("confirmation", 24, high)}
    if set(rows) != {(*case, group) for case in cases for group in (1, 2, 3)}:
        raise ValueError("Missing or unexpected cases")
    trace_owners = {}
    for key, pair in rows.items():
        hashes = {entry["trace_sha256"] for entry in pair.values()}
        if set(pair) != set(ARMS) or len(hashes) != 1:
            raise ValueError(f"Trace mismatch: {key}")
        digest = hashes.pop()
        if digest in trace_owners:
            raise ValueError(f"Repeated trace: {key} and {trace_owners[digest]}")
        trace_owners[digest] = key
    return rows


def quantize(values):
    return {"median": median(values), "min": min(values), "max": max(values)}


def summarize(rows):
    by_case = defaultdict(list)
    for (phase, window, rate, group), arms in sorted(rows.items()):
        for arm in ARMS:
            by_case[phase, window, rate, arm].append(arms[arm])
    series = []
    for (phase, window, rate, arm), arms in by_case.items():
        result = {"phase": phase, "window_s": window, "rate_rps": rate, "arm": arm}
        for metric in ("output_tps", "preemptions", "mean_queue_ms", "kv_tokens"):
            result[metric] = quantize([entry[metric] for entry in arms])
        for request_class in CLASSES:
            for suffix in ("goodput_rps", "ttft_p95_ms", "attainment"):
                metric = f"{request_class}_{suffix}"
                result[metric] = quantize([entry[metric] for entry in arms])
            for suffix in ("slo_met", "requests", "miss_ttft_only", "miss_itl_only", "miss_both"):
                metric = f"{request_class}_{suffix}"
                result[metric] = sum(entry[metric] for entry in arms)
        series.append(result)
    return series


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_chart_data(destination, series):
    for phase in PHASES:
        for arm in ARMS:
            rows = [
                row for row in series
                if row["phase"] == phase and row["arm"] == arm and row["window_s"] == 24
            ]
            write_csv(
                destination / f"{phase}-{arm}.csv",
                [
                    {
                        "rate": row["rate_rps"],
                        **{
                            f"{kind}_{stat}": row[f"{kind}_goodput_rps"][stat]
                            for kind in CLASSES for stat in ("median", "min", "max")
                        },
                    }
                    for row in rows
                ],
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.data)
    series = summarize(rows)
    write_csv(args.output / "rounds.csv", [
        pair[arm] for _, pair in sorted(rows.items()) for arm in ARMS
    ])
    comparisons = []
    for _, pair in sorted(rows.items()):
        for baseline in ("fp16", "separate"):
            exact = pair["exact"]
            other = pair[baseline]
            comparisons.append({
                **{
                    key: exact[key]
                    for key in ("phase", "window_s", "rate_rps", "group", "trace_sha256")
                },
                "baseline": baseline,
                **{
                    f"delta_{metric}": exact[metric] - other[metric]
                    for metric in (
                        "kv_tokens", "short_goodput_rps", "long_goodput_rps",
                        "short_attainment", "long_attainment", "short_ttft_p95_ms",
                        "long_ttft_p95_ms", "preemptions", "output_tps",
                    )
                },
            })
    write_csv(args.output / "paired.csv", comparisons)
    (args.output / "summary.json").write_text(json.dumps(series, indent=2) + "\n")
    write_chart_data(args.output, series)


if __name__ == "__main__":
    main()
