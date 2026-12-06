import argparse
import csv
import gzip
import json
import re
from pathlib import Path
from statistics import median

CAPACITIES = {"separate-low": 9728, "exact-low": 9728, "exact-high": 14848}
COMPARISONS = {
    "capacity": ("exact-low", "exact-high"),
    "implementation": ("separate-low", "exact-low"),
    "combined": ("separate-low", "exact-high"),
}


def load_rows(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def request_trace(rows):
    return [
        [(r["scheduled"], r["input"], r["tokens"]) for r in row["responses"]]
        for row in rows
    ]


def load_run(directory, capacity, reference):
    log = (directory / "server.log").read_text()
    sizes = re.findall(r"GPU KV cache size: ([\d,]+) tokens", log)
    if not sizes or int(sizes[-1].replace(",", "")) != capacity:
        raise ValueError(f"Expected {capacity} KV tokens in {directory}, got {sizes}")
    rows = load_rows(directory / "results.json.gz")
    if [row["round"] for row in rows] != [1, 2, 3] or request_trace(rows) != reference:
        raise ValueError(f"Request trace differs from the archive in {directory}")
    if any(row["offer_rps"] != 6 or row["int8_pct"] != 100 for row in rows):
        raise ValueError(f"Unexpected arrival rate or INT8 routing in {directory}")
    return [
        {
            "long_ttft_p95_ms": row["long"]["ttft_p95_ms"],
            "output_tps": row["output_tps"],
            "preemptions": row["preemptions"],
            "short_goodput_rps": row["short"]["goodput_rps"],
        }
        for row in rows
    ]


def changes(before, after):
    ttft_delta = after["long_ttft_p95_ms"] - before["long_ttft_p95_ms"]
    throughput_delta = after["output_tps"] - before["output_tps"]
    return {
        "long_ttft_p95_delta_ms": ttft_delta,
        "long_ttft_p95_change_pct": 100 * ttft_delta / before["long_ttft_p95_ms"],
        "output_tps_change_pct": 100 * throughput_delta / before["output_tps"],
        "preemptions_delta": after["preemptions"] - before["preemptions"],
    }


def summarize(root, reference):
    reference_trace = request_trace(load_rows(reference))
    with (root / "orders.tsv").open(newline="") as stream:
        orders = list(csv.reader(stream, delimiter="\t"))
    if (
        [row[0] for row in orders if row] != ["1", "2", "3"]
        or any(len(row) != 4 or set(row[1:]) != set(CAPACITIES) for row in orders)
        or any(
            len(set(column)) != len(CAPACITIES)
            for column in zip(*(row[1:] for row in orders), strict=True)
        )
    ):
        raise ValueError("Expected each configuration once in each startup position")

    groups = []
    for number, *order in orders:
        runs = {
            arm: load_run(root / f"group-{number}" / arm, capacity, reference_trace)
            for arm, capacity in CAPACITIES.items()
        }
        rounds = []
        for index in range(3):
            metrics = {arm: rows[index] for arm, rows in runs.items()}
            rounds.append(
                {
                    "round": index + 1,
                    "metrics": metrics,
                    "changes": {
                        name: changes(metrics[before], metrics[after])
                        for name, (before, after) in COMPARISONS.items()
                    },
                }
            )
        groups.append({"group": int(number), "start_order": order, "rounds": rounds})

    medians = {
        name: {
            metric: median(
                row["changes"][name][metric]
                for group in groups
                for row in group["rounds"]
            )
            for metric in (
                "long_ttft_p95_delta_ms",
                "long_ttft_p95_change_pct",
                "output_tps_change_pct",
                "preemptions_delta",
            )
        }
        for name in COMPARISONS
    }
    return {
        "kv_tokens": CAPACITIES,
        "groups": groups,
        "median_paired_changes": medians,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.reference), indent=2))
