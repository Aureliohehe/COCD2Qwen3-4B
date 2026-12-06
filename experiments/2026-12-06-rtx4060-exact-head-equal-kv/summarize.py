import argparse
import gzip
import json
import re
from pathlib import Path
from statistics import median

KV_TOKENS = 9728
ORDERS = (("separate", "exact"), ("exact", "separate"))


def load_run(directory):
    log = (directory / "server.log").read_text()
    sizes = re.findall(r"GPU KV cache size: ([\d,]+) tokens", log)
    if not sizes or int(sizes[-1].replace(",", "")) != KV_TOKENS:
        raise ValueError(f"Unexpected final KV capacity in {directory}: {sizes}")
    with gzip.open(directory / "results.json.gz", "rt", encoding="utf-8") as stream:
        rows = json.load(stream)
    if [row["round"] for row in rows] != [1, 2, 3]:
        raise ValueError(f"Expected three ordered replays in {directory}")
    for row in rows:
        if (
            row["offer_rps"] != 6
            or row["int8_pct"] != 100
            or len(row["responses"]) != 48
            or row["short"]["requests"] != 32
            or row["long"]["requests"] != 16
        ):
            raise ValueError(f"Unexpected replay configuration in {directory}")
    return rows


def trace(rows):
    return [
        [(r["scheduled"], r["input"], r["tokens"]) for r in row["responses"]]
        for row in rows
    ]


def metrics(row):
    return {
        "long_ttft_p95_ms": row["long"]["ttft_p95_ms"],
        "output_tps": row["output_tps"],
        "preemptions": row["preemptions"],
        "short_goodput_rps": row["short"]["goodput_rps"],
    }


def summarize(root, reference):
    with gzip.open(reference, "rt", encoding="utf-8") as stream:
        reference_trace = trace(json.load(stream))
    pairs = []
    for index, order in enumerate(ORDERS, start=1):
        separate = load_run(root / f"pair-{index}" / "separate")
        exact = load_run(root / f"pair-{index}" / "exact")
        if trace(separate) != reference_trace or trace(exact) != reference_trace:
            raise ValueError(f"Pair {index} does not match the archived request trace")
        rounds = []
        for control, treatment in zip(separate, exact, strict=True):
            before, after = metrics(control), metrics(treatment)
            ttft_ratio = after["long_ttft_p95_ms"] / before["long_ttft_p95_ms"]
            throughput_ratio = after["output_tps"] / before["output_tps"]
            rounds.append(
                {
                    "round": control["round"],
                    "separate": before,
                    "exact": after,
                    "ttft_change_pct": 100 * (ttft_ratio - 1),
                    "throughput_change_pct": 100 * (throughput_ratio - 1),
                }
            )
        pairs.append({"pair": index, "start_order": order, "rounds": rounds})
    return {
        "kv_tokens": KV_TOKENS,
        "pairs": pairs,
        "median_paired_change_pct": {
            key: median(row[key] for pair in pairs for row in pair["rounds"])
            for key in ("ttft_change_pct", "throughput_change_pct")
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(args.root, args.reference), indent=2))
