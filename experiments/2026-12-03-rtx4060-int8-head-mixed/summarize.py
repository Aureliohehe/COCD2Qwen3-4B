import argparse
import csv
import gzip
import json
import re
from pathlib import Path
from statistics import median

MODES = ("fp16", "int8-8", "int8-12")
RUNS = ("mixed-fp16-r1", "mixed-int8-r12", "mixed-fp16-r23", "mixed-int8-r3")


def arrival_schedule(row):
    return [(r["scheduled"], r["input"], r["tokens"]) for r in row["responses"]]


def write_csv(path, rows):
    with path.open("w") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def load_rows(directory):
    results = []
    for run in RUNS:
        root = directory / run
        log = (root / "server.log").read_text()
        match = re.search(r"GPU KV cache size: ([\d,]+) tokens", log)
        if not match:
            raise ValueError(f"Missing KV allocation in {run}")
        capacity = int(match[1].replace(",", ""))
        with gzip.open(root / "results.json.gz", "rt", encoding="utf-8") as raw:
            for row in json.load(raw):
                row["kv_tokens"] = capacity
                results.append(row)
    return results


def flatten(row):
    return {
        "offer_rps": row["offer_rps"],
        "round": row["round"],
        "mode": row["mode"],
        "kv_tokens": row["kv_tokens"],
        "int8_pct": row["int8_pct"],
        "kv_peak_pct": row["kv_peak_pct"],
        "waiting_peak": row["waiting_peak"],
        "mean_queue_ms": row["mean_queue_ms"],
        "preemptions": row["preemptions"],
        "output_tps": row["output_tps"],
        **{
            f"{kind}_{key}": value
            for kind in ("short", "long")
            for key, value in row[kind].items()
        },
    }


def plot(rows, target):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(9, 6.8), layout="constrained")
    for mode, color, marker in zip(
        MODES, ("#4c5b72", "#ad6841", "#9d2532"), ("o", "s", "^"), strict=True
    ):
        data = [row for row in rows if row["mode"] == mode]
        for ax, metric, ylabel, factor in zip(
            axes.flat,
            (
                "long_ttft_p95_ms",
                "short_ttft_p95_ms",
                "short_goodput_rps",
                "preemptions",
            ),
            (
                "Long request P95 TTFT (s)",
                "Short request P95 TTFT (s)",
                "Short requests meeting SLO / s",
                "Preemptions per replay",
            ),
            (0.001, 0.001, 1.0, 1.0),
            strict=True,
        ):
            ax.plot(
                [r["offer_rps"] for r in data],
                [factor * r[metric] for r in data],
                marker=marker,
                color=color,
                label=mode.upper(),
                linewidth=2,
            )
            ax.set(
                xlabel="Offered requests / s",
                ylabel=ylabel,
                ylim=(0, None),
                xticks=(2, 4, 6, 8),
            )
            ax.grid(axis="y", alpha=0.2)
    axes[0, 0].legend(frameon=False)
    fig.suptitle(
        "Mixed load, equal GPU memory budget | RTX 4060 Laptop", fontweight="bold"
    )
    fig.savefig(target, dpi=175)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    rows = load_rows(args.directory)
    assert len(rows) == 30
    groups = {}
    for row in rows:
        key = (row["offer_rps"], row["round"])
        group = groups.setdefault(key, {})
        assert row["mode"] not in group
        group[row["mode"]] = row
    for group in groups.values():
        assert set(group) == set(MODES)
        assert all(
            arrival_schedule(row) == arrival_schedule(group["fp16"])
            for row in group.values()
        )

    results = [
        flatten(group[name]) for _, group in sorted(groups.items()) for name in MODES
    ]
    write_csv(args.directory / "rounds.csv", results)
    comparisons = []
    for (rate, index), group in sorted(groups.items()):
        candidate = flatten(group["int8-12"])
        for control in ("fp16", "int8-8"):
            baseline = flatten(group[control])
            comparisons.append(
                {
                    "offer_rps": rate,
                    "round": index,
                    "control": control,
                    **{
                        f"{metric}_delta": candidate[metric] - baseline[metric]
                        for metric in (
                            "long_ttft_p95_ms",
                            "short_goodput_rps",
                            "short_ttft_p95_ms",
                            "preemptions",
                            "mean_queue_ms",
                            "output_tps",
                        )
                    },
                }
            )
    write_csv(args.directory / "paired-deltas.csv", comparisons)
    fields = tuple(
        key for key in results[0] if key not in ("offer_rps", "round", "mode")
    )
    summary = []
    for rate in sorted({row["offer_rps"] for row in results}):
        for mode in MODES:
            samples = [
                row
                for row in results
                if (row["offer_rps"], row["mode"]) == (rate, mode)
            ]
            summary.append(
                {
                    "offer_rps": rate,
                    "mode": mode,
                    "pairs": len(samples),
                    **{key: median(row[key] for row in samples) for key in fields},
                    "long_ttft_p95_ms_min": min(
                        row["long_ttft_p95_ms"] for row in samples
                    ),
                    "long_ttft_p95_ms_max": max(
                        row["long_ttft_p95_ms"] for row in samples
                    ),
                }
            )
    write_csv(args.directory / "summary.csv", summary)
    if args.plot:
        plot(summary, args.plot)


if __name__ == "__main__":
    main()
