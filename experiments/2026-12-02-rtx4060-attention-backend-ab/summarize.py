import csv
import json
import sys
from pathlib import Path
from statistics import median


BACKENDS = ("FLASH_ATTN", "TRITON_ATTN")
CASES = ("b2_k3584", "b2_k512", "b1_k3584", "b1_k512")
ATTENTION_KERNELS = {
    "FLASH_ATTN": ("flash_fwd_splitkv", "flash_fwd_kernel"),
    "TRITON_ATTN": ("unified_attention", "reduce_segments"),
}


def load_round(root, pair, backend):
    run_dir = root / f"pair-{pair}" / backend
    records = json.loads((run_dir / "forward.json").read_text())
    return {record["case"]: record for record in records}


def attention_us(root, backend, case):
    path = root / "pair-3" / backend / "trace" / f"{case}.rank0.kernels.json"
    rows = json.loads(path.read_text())["kernels"]
    matched = [
        row["us"]
        for row in rows
        if any(name in row["name"] for name in ATTENTION_KERNELS[backend])
    ]
    if not matched:
        raise ValueError(f"No attention kernels found in {path}")
    return round(sum(matched), 2)


def main():
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).parent
    results = {
        (pair, backend): load_round(root, pair, backend)
        for pair in range(1, 4)
        for backend in BACKENDS
    }
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "case", "batch", "kv_tokens", "pair", "fa2_median_us", "triton_median_us",
            "triton_latency_reduction_pct", "fa2_sample_spread_pct",
            "triton_sample_spread_pct", "fa2_attention_us", "triton_attention_us",
        )
    )
    for case in CASES:
        medians = {backend: [] for backend in BACKENDS}
        reductions = []
        for pair in range(1, 4):
            flash, triton = (results[pair, backend][case] for backend in BACKENDS)
            requests = flash["requests"]
            if requests != triton["requests"]:
                raise ValueError(f"Mismatched request shapes in pair {pair}: {case}")
            flash_us, triton_us = (record["median_us"] for record in (flash, triton))
            reduction = 100 * (1 - triton_us / flash_us)
            reductions.append(reduction)
            for backend, latency in zip(BACKENDS, (flash_us, triton_us)):
                medians[backend].append(latency)
            profiles = (
                [attention_us(root, backend, case) for backend in BACKENDS]
                if pair == 3 else ["", ""]
            )
            writer.writerow(
                [
                    case, len(requests), requests[0]["kv_len"], pair,
                    f"{flash_us:.2f}", f"{triton_us:.2f}", f"{reduction:.2f}",
                    *(
                        f"{record['ranks'][0]['latency_us']['sample_spread_pct']:.2f}"
                        for record in (flash, triton)
                    ),
                    *profiles,
                ]
            )
        writer.writerow(
            [
                case, len(requests), requests[0]["kv_len"], "median",
                *(f"{median(medians[backend]):.2f}" for backend in BACKENDS),
                f"{median(reductions):.2f}", "", "", "", "",
            ]
        )


if __name__ == "__main__":
    main()
