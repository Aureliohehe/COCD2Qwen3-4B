import csv
import gzip
import json
import sys
from pathlib import Path


SPLIT_KV = "flash::flash_fwd_splitkv_kernel"
COMBINE = "flash::flash_fwd_splitkv_combine_kernel"


def split_kv_grids(path):
    with gzip.open(path, "rt") as trace:
        events = json.load(trace)["traceEvents"]
    return "|".join(
        "x".join(map(str, grid))
        for grid in sorted(
            {
                tuple(event["args"]["grid"])
                for event in events
                if event.get("cat") == "kernel" and f"{SPLIT_KV}<" in event["name"]
            }
        )
    )


def rows(root, round_name):
    for case in json.loads((root / "forward.json").read_text()):
        name = case["case"]
        requests = case["requests"]
        rank = case["ranks"][0]
        prefix = root / "trace" / f"{name}.rank0"
        data = json.loads(Path(f"{prefix}.kernels.json").read_text())
        kernels = {kernel["name"]: kernel for kernel in data["kernels"]}
        yield (
            round_name,
            name,
            len(requests),
            requests[0]["kv_len"],
            f"{case['median_us']:.2f}",
            f"{rank['latency_us']['sample_spread_pct']:.2f}",
            kernels[SPLIT_KV]["us"],
            kernels[COMBINE]["us"],
            f"{kernels[SPLIT_KV]['pct'] + kernels[COMBINE]['pct']:.2f}",
            kernels["marlin::Marlin"]["us"],
            kernels["vllm::reshape_and_cache_flash_kernel"]["us"],
            split_kv_grids(Path(f"{prefix}.trace.json.gz")),
            rank["graph_vs_eager"]["relative_rms"],
        )


def main():
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).parent
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        (
            "round",
            "case",
            "batch",
            "kv_tokens",
            "decode_median_us",
            "sample_spread_pct",
            "split_kv_us",
            "combine_us",
            "split_kv_total_gpu_activity_pct",
            "marlin_us",
            "kv_cache_write_us",
            "split_kv_grid",
            "graph_vs_eager_relative_rms",
        )
    )
    writer.writerows(rows(root, "initial"))
    writer.writerows(rows(root / "confirmation", "confirmation"))


if __name__ == "__main__":
    main()
