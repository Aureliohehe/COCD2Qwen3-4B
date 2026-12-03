import argparse
import csv
import json
from pathlib import Path
from statistics import median

METRICS = (
    "int8_pct",
    "output_tps",
    "goodput_rps",
    "ttft_p95_ms",
    "itl_p95_ms",
    "queue_mean_ms",
)


def arrival_plan(row):
    return [(r["scheduled"], r["input"], r["tokens"]) for r in row["responses"]]


def write_csv(path, rows):
    with path.open("w") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    results = json.loads((args.directory / "results.json").read_text())
    pairs = {}
    assert len(results) == 20
    for row in results:
        int8, fp16 = sum(row["int8_rows"]), sum(row["fp16_rows"])
        row["int8_pct"] = 100 * int8 / (int8 + fp16)
        key = (row["offer_rps"], row["round"])
        pair = pairs.setdefault(key, {})
        assert row["threshold"] not in pair
        pair[row["threshold"]] = row

    paired = []
    for (rate, round_index), pair in sorted(pairs.items()):
        small, large = pair[8], pair[12]
        assert arrival_plan(small) == arrival_plan(large)
        paired.append(
            {
                "offered_rps": rate,
                "round": round_index,
                **{
                    f"{metric}_{gate}": pair[gate][metric]
                    for metric in METRICS
                    for gate in (8, 12)
                },
                **{
                    f"{metric}_delta": large[metric] - small[metric]
                    for metric in METRICS
                },
                "actual_m9_to_m12_int8": sum(large["int8_rows"][9:13]),
                "output_tps_pct_delta": 100
                * (large["output_tps"] / small["output_tps"] - 1),
                "ttft_p95_pct_delta": 100
                * (large["ttft_p95_ms"] / small["ttft_p95_ms"] - 1),
                "preemptions_8": small["preemptions"],
                "preemptions_12": large["preemptions"],
            }
        )
    write_csv(args.directory / "pairs.csv", paired)

    summary = []
    for rate in sorted({row["offered_rps"] for row in paired}):
        rows = [row for row in paired if row["offered_rps"] == rate]
        result = {"offered_rps": rate, "pairs": len(rows)}
        for metric in (
            "int8_pct",
            "output_tps",
            "goodput_rps",
            "ttft_p95_ms",
            "queue_mean_ms",
        ):
            result[f"{metric}_8"] = median(row[f"{metric}_8"] for row in rows)
            result[f"{metric}_12"] = median(row[f"{metric}_12"] for row in rows)
        for metric in (
            "output_tps_pct_delta",
            "ttft_p95_pct_delta",
            "goodput_rps_delta",
        ):
            delta = [row[metric] for row in rows]
            result[f"{metric}_median"] = median(delta)
            result[f"{metric}_min"] = min(delta)
            result[f"{metric}_max"] = max(delta)
        summary.append(result)
    write_csv(args.directory / "summary.csv", summary)


if __name__ == "__main__":
    main()
