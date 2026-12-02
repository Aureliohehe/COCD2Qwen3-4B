import csv
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("source_trace", "kernel", "calls", "total_us", "gpu_kernel_pct"))
    for path in sorted(Path(sys.argv[1]).glob("sampled_b*.pt.trace.json.gz")):
        with gzip.open(path, "rt") as trace:
            events = json.load(trace)["traceEvents"]
        kernels = [
            event for event in events
            if event.get("cat") == "kernel" and event.get("ph") == "X"
        ]
        total = sum(event["dur"] for event in kernels)
        selected = defaultdict(list)
        for event in kernels:
            name = event["name"]
            if name.startswith("triton_") and ("rms_norm" in name or "mul_silu" in name):
                selected[name].append(event["dur"])
        for name, durations in sorted(selected.items(), key=lambda item: -sum(item[1])):
            duration = sum(durations)
            writer.writerow(
                (path.name, name, len(durations), f"{duration:.3f}", f"{100 * duration / total:.4f}")
            )


if __name__ == "__main__":
    main()
