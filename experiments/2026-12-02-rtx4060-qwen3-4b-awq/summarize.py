import csv
import gzip
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path

root = Path(__file__).parent
gpu_samples = []
with (root / "gpu.csv").open() as handle:
    for row in csv.DictReader(handle, skipinitialspace=True):
        try:
            stamp = datetime.strptime(row["timestamp"], "%Y/%m/%d %H:%M:%S.%f")
            gpu_samples.append((stamp.timestamp(), int(row["memory.used [MiB]"])))
        except (KeyError, TypeError, ValueError):
            continue

for result in json.loads((root / "latency.json").read_text()):
    memory = [
        used for stamp, used in gpu_samples
        if result["start_epoch"] <= stamp <= result["end_epoch"]
    ]
    print(
        result["mode"], result["batch"],
        *(f"{result[key]:.4f}" for key in ("mean_s", "p50_s", "p95_s", "output_tokens_per_s")),
        f"memory={max(memory) if memory else 'N/A'} MiB ({len(memory)} samples)",
    )

for path in sorted((root / "trace").glob("*.json*")):
    if ".trace.json" not in path.name:
        continue
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as handle:
        events = json.load(handle)["traceEvents"]
    kernels = defaultdict(lambda: [0.0, 0])
    for event in events:
        if event.get("cat") == "kernel" and event.get("ph") == "X":
            row = kernels[event["name"]]
            row[0] += event["dur"]
            row[1] += 1
    total = sum(row[0] for row in kernels.values())
    print(path.name, "total kernel ms", round(total / 1000, 3), "launches", sum(row[1] for row in kernels.values()))
    for index, (name, (duration, count)) in enumerate(
        sorted(kernels.items(), key=lambda item: item[1][0], reverse=True)
    ):
        if index < 12 or any(pattern in name.lower() for pattern in ("topk", "top_k", "topp", "top_p", "sampl")):
            print(f"{index + 1:>3}  {duration / 1000:>8.3f} ms {duration / total:>7.2%} {count:>5}  {name[:220]}")
