import json
import math
import re
import sys
from pathlib import Path
from statistics import median


def p95(values):
    return sorted(values)[math.ceil(0.95 * len(values)) - 1]


def run_summary(run):
    raw = json.loads((run / "results.json").read_text())
    log = (run / "run.log").read_text()
    kv = re.search(r"GPU KV cache size: ([\d,]+) tokens", log)
    memory = re.search(r"Model loading took ([\d.]+) GiB memory", log)
    if kv is None or memory is None:
        raise ValueError(f"Missing KV capacity or model memory in {run}")
    result = {
        "mode": raw["mode"],
        "kv_tokens": int(kv[1].replace(",", "")),
        "model_gib": float(memory[1]),
        "arc_correct": sum(row["predicted"] == row["target"] for row in raw["arc"]),
        "arc_count": len(raw["arc"]),
        "batches": {},
    }
    for batch, rows in raw["batches"].items():
        ttft = [value for row in rows for value in row["ttft_ms"]]
        itl = [value for row in rows for value in row["itl_ms"]]
        token_counts = [sum(map(len, row["tokens"])) for row in rows]
        tput = [
            1000 * count / row["wall_ms"]
            for count, row in zip(token_counts, rows, strict=True)
        ]
        result["batches"][batch] = {
            "ttft_p50_ms": median(ttft),
            "ttft_p95_ms": p95(ttft),
            "itl_p50_ms": median(itl),
            "itl_p95_ms": p95(itl),
            "output_tps_p50": median(tput),
        }
    return result, raw


def main():
    data = {Path(path).name: run_summary(Path(path)) for path in sys.argv[1:]}
    summary = {key: pair[0] for key, pair in data.items()}
    for name in list(summary):
        if not name.endswith("-int8"):
            continue
        pair = name.removesuffix("-int8")
        base = f"{pair}-fp16"
        if base not in summary:
            continue
        a, b = summary[base], summary[name]
        base_arc, int8_arc = data[base][1]["arc"], data[name][1]["arc"]
        assert [row["id"] for row in base_arc] == [row["id"] for row in int8_arc]
        summary[pair] = {
            "arc_agreements": sum(
                left["predicted"] == right["predicted"]
                for left, right in zip(base_arc, int8_arc, strict=True)
            ),
            "batches": {
                batch: {
                    f"{metric}_delta_pct": 100
                    * (value / a["batches"][batch][metric] - 1)
                    for metric, value in row.items()
                }
                for batch, row in b["batches"].items()
            },
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
