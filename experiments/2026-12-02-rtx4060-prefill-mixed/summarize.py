import csv
import gzip
import json
import sys
from collections import Counter
from pathlib import Path
from statistics import median


def load_json(path):
    return json.loads(path.read_text())


def rows(root, phase):
    for case in load_json(root / phase / "forward.json"):
        name = case["case"]
        rank = case["ranks"][0]
        metrics = load_json(root / phase / "trace" / f"{name}.rank0.kernels.json")
        marlin, = [item for item in metrics["kernels"] if item["name"] == "marlin::Marlin"]
        flash = [item for item in metrics["kernels"] if "flash_fwd" in item["name"]]
        yield {
            "phase": phase,
            "case": name,
            "requests": len(case["requests"]),
            "query_tokens": sum(req["query_len"] for req in case["requests"]),
            "forward_us": round(case["median_us"], 2),
            "spread_pct": round(rank["latency_us"]["sample_spread_pct"], 2),
            "marlin_us": marlin["us"],
            "marlin_calls": marlin["calls"],
            "flash_us": round(sum(item["us"] for item in flash), 2),
            "flash_calls": sum(item["calls"] for item in flash),
            "relative_rms": rank["graph_vs_eager"]["relative_rms"],
        }


def native(root):
    results = load_json(root / "native" / "latency.json")
    rows = []
    for shape, item in results.items():
        path = root / "native" / f"p{shape}.trace.json.gz"
        row = {
            "shape": int(shape),
            "e2e_us": round(median(item["round_medians_us"]), 2),
            "round_medians_us": item["round_medians_us"],
        }
        if path.exists():
            with gzip.open(path, "rt") as trace:
                events = json.load(trace)["traceEvents"]
            events = [event for event in events if event.get("cat") == "kernel" and event.get("ph") == "X"]
            marlin = [event for event in events if "marlin::Marlin<" in event["name"]]
            row["marlin_calls"] = len(marlin)
            row["marlin_us"] = round(sum(event["dur"] for event in marlin), 2)
            row["configs"] = dict(Counter(
                event["name"].split("marlin::Marlin<", 1)[1].split(">", 1)[0]
                for event in marlin
            ))
        rows.append(row)
    return rows


def main():
    root = Path(sys.argv[1])
    if len(sys.argv) > 2 and sys.argv[2] == "native":
        print(json.dumps(native(root), indent=2))
    else:
        data = [row for phase in ("scan", "confirm") for row in rows(root, phase)]
        writer = csv.DictWriter(sys.stdout, lineterminator="\n", fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


if __name__ == "__main__":
    main()
