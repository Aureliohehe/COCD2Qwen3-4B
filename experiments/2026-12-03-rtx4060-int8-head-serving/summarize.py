import argparse
import csv
import json
import re
from pathlib import Path
from statistics import median

ARMS = (
    "equal-kv-fp16",
    "equal-kv-int8",
    "equal-memory-int8",
    "equal-memory-fp16",
)


def summaries(directory):
    for arm in ARMS:
        data = json.loads((directory / arm / "results.json").read_text())
        log = (directory / arm / "server.log").read_text()
        budget, mode = arm.rsplit("-", 1)
        match = re.search(r"GPU KV cache size: ([\d,]+) tokens", log)
        kv_tokens = int(match[1].replace(",", ""))
        assert len(data) == 6 and all(r["server_queue_count"] == r["n"] for r in data)
        for case in data:
            int8_steps = sum(case["int8_rows"])
            fp16_steps = sum(case["fp16_rows"])
            steps = int8_steps + fp16_steps
            assert steps and (mode == "int8" or int8_steps == 0)
            yield {
                "budget": budget,
                "mode": mode,
                "kv_tokens": kv_tokens,
                "itl_p50_ms": 1000
                * median(t for response in case["responses"] for t in response["itl"]),
                **{
                    key: case[key]
                    for key in (
                        "workload",
                        "offer_rps",
                        "n",
                        "slo_met",
                        "goodput_rps",
                        "throughput_rps",
                        "output_tps",
                        "ttft_p95_ms",
                        "itl_p95_ms",
                        "queue_mean_ms",
                        "preemptions",
                    )
                },
                "int8_steps": int8_steps,
                "steps": steps,
                "int8_pct": 100 * int8_steps / steps,
                "steps_over_8_pct": 100 * sum(case["fp16_rows"][9:]) / steps,
            }


def plot(rows, outfile):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(
        2, 2, figsize=(9, 6.7), layout="constrained", sharey="col"
    )
    for i, budget in enumerate(("equal-kv", "equal-memory")):
        for j, workload in enumerate(("short", "mixed")):
            ax = axes[i, j]
            for mode, color, marker in (
                ("fp16", "#526785", "o"),
                ("int8", "#b43c32", "s"),
            ):
                cases = sorted(
                    (
                        r
                        for r in rows
                        if (r["budget"], r["workload"], r["mode"])
                        == (budget, workload, mode)
                    ),
                    key=lambda r: r["offer_rps"],
                )
                ax.plot(
                    [r["offer_rps"] for r in cases],
                    [r["goodput_rps"] for r in cases],
                    marker=marker,
                    color=color,
                    label=mode.upper(),
                    linewidth=2,
                )
                ax.set_xticks([r["offer_rps"] for r in cases])
            ax.set_title(f"{budget.replace('-', ' ').title()} / {workload.title()}")
            ax.set(xlabel="Offered requests / s", ylabel="Requests meeting SLO / s")
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", alpha=0.23)
            ax.legend(frameon=False)
    fig.suptitle("Qwen3-4B-AWQ on RTX 4060 Laptop", fontweight="bold")
    fig.savefig(outfile, dpi=180)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    rows = list(summaries(args.directory))
    with (args.directory / "summary.csv").open("w") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if args.plot:
        plot(rows, args.plot)


if __name__ == "__main__":
    main()
