import csv
import gzip
import json
import re
import sys
from pathlib import Path


def read_trace(trace):
    with gzip.open(trace, "rt") as handle:
        events = json.load(handle)["traceEvents"]
    return [event for event in events if event.get("cat") == "kernel" and event.get("ph") == "X"]


def probe_stats(root):
    stats = {}
    tokens = {}
    for mode in ("off", "on"):
        path = root / "probe" / mode
        log = (path / "run.log").read_text()
        matches = [int(count) for count in re.findall(r"Fused QK Norm\+RoPE on (\d+) sites", log)]
        kernels = read_trace(next((path / "trace").glob("*.trace.json.gz")))
        fused = [
            event for event in kernels
            if re.search(r"fused.*qk.*norm.*rope|qk.*norm.*rope.*kernel", event["name"], re.I)
        ]
        rotary = [
            event for event in kernels
            if "rotary_embedding" in event["name"].lower() and event not in fused
        ]
        # These two generated symbols are identified by their Q/K operands
        # and consumers in the archived v0.34.0 Inductor excerpts.
        qk_norm = [
            event for event in kernels
            if mode == "off" and event["name"] in {"triton_red_fused_1", "triton_red_fused_3"}
        ]
        stats[mode] = {
            "pattern_matches_per_compile": matches,
            "fused_kernel_launches": len(fused),
            "fused_kernel_names": sorted({event["name"].split("<", 1)[0] for event in fused}),
            "fused_kernel_total_us": round(sum(event["dur"] for event in fused), 3),
            "standalone_rotary_kernel_launches": len(rotary),
            "standalone_rotary_kernel_total_us": round(sum(event["dur"] for event in rotary), 3),
            "standalone_qk_norm_kernel_launches": len(qk_norm),
            "standalone_qk_norm_kernel_total_us": round(sum(event["dur"] for event in qk_norm), 3),
            "qk_norm_rope_path_total_us": round(
                sum(event["dur"] for event in fused + rotary + qk_norm), 3
            ),
            "all_kernel_total_us": round(sum(event["dur"] for event in kernels), 3),
        }
        tokens[mode] = json.loads((path / "probe-tokens.json").read_text())
    stats["probe_greedy_tokens_equal"] = tokens["off"] == tokens["on"]
    return stats


def timing_table(root):
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow((
        "pair", "batch", "off_p50_s", "on_p50_s", "on_p50_reduction_pct",
        "off_p95_s", "on_p95_s", "off_output_tokens_per_s", "on_output_tokens_per_s",
    ))
    for pair in range(1, 4):
        modes = [json.loads((root / f"pair-{pair}" / mode / "latency.json").read_text())
                 for mode in ("off", "on")]
        for off, on in zip(*modes, strict=True):
            assert off["batch"] == on["batch"]
            writer.writerow((
                pair, off["batch"], f"{off['p50_s']:.5f}", f"{on['p50_s']:.5f}",
                f"{100 * (1 - on['p50_s'] / off['p50_s']):.2f}",
                f"{off['p95_s']:.5f}", f"{on['p95_s']:.5f}",
                f"{off['output_tokens_per_s']:.2f}", f"{on['output_tokens_per_s']:.2f}",
            ))


def main():
    root = Path(__file__).parent
    if sys.argv[1] == "probe":
        print(json.dumps(probe_stats(root), indent=2))
    else:
        timing_table(root)


if __name__ == "__main__":
    main()
