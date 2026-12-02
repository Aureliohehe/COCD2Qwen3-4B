import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def read_events(path):
    with gzip.open(path, "rt") as handle:
        return json.load(handle)["traceEvents"]


def attribute(events):
    ranges = [event for event in events
              if event.get("cat") == "user_annotation" and event.get("ph") == "X"
              and event["name"].startswith("QWEN_LM_HEAD/")]
    assert ranges
    correlations = set()
    for event in events:
        if event.get("cat") not in {"cuda_runtime", "cuda_driver"} or "ts" not in event:
            continue
        for span in ranges:
            if (event["pid"], event["tid"]) != (span["pid"], span["tid"]):
                continue
            if span["ts"] <= event["ts"] < span["ts"] + span["dur"]:
                corr = event["args"].get("correlation")
                if corr is not None:
                    correlations.add(corr)
                break
    total_us = 0.0
    attributed = defaultdict(list)
    for event in events:
        if event.get("cat") != "kernel" or event.get("ph") != "X":
            continue
        total_us += event["dur"]
        if event["args"].get("correlation") in correlations:
            attributed[event["name"]].append(event["dur"])
    assert attributed, (len(ranges), len(correlations))
    total_attributed = sum(sum(times) for times in attributed.values())
    return {
        "annotation_count": len(ranges),
        "all_gpu_kernel_us": total_us,
        "lm_head_gpu_kernel_us": total_attributed,
        "lm_head_pct_of_gpu_kernel_time": 100 * total_attributed / total_us,
        "kernels": [
            {"name": name, "count": len(times), "total_us": sum(times), "median_us": median(times)}
            for name, times in sorted(attributed.items(), key=lambda x: -sum(x[1]))
        ],
    }


def main():
    out = Path(sys.argv[1])
    records = {}
    for batch in (1, 2):
        records[str(batch)] = attribute(read_events(out / f"batch-{batch}.trace.json.gz"))
    print(json.dumps(records, indent=2))


if __name__ == "__main__":
    main()
