import argparse
import gzip
import json
import re
from pathlib import Path
from statistics import median

MODES = ("fp16", "separate", "shared")


def memory_info(log_file):
    log = log_file.read_text()
    kv = re.search(r"GPU KV cache size: ([\d,]+) tokens", log)
    memory = re.search(r"Model loading took ([\d.]+) GiB memory", log)
    if kv is None or memory is None:
        raise ValueError(f"Missing engine memory information in {log_file}")
    return {
        "kv_tokens": int(kv[1].replace(",", "")),
        "weights_gib": float(memory[1]),
    }


def model_summary(root):
    out = {}
    ids_ref = None
    prediction_ref = None
    modes = MODES
    if (root / "exact" / "results.json").is_file():
        modes = (*modes, "exact")
    for mode in modes:
        location = root / mode
        data = json.loads((location / "results.json").read_text())
        questions = data["arc"]
        ids = [item["id"] for item in questions]
        predictions = [item["predicted"] for item in questions]
        if ids_ref is None:
            ids_ref = ids
            prediction_ref = predictions
        assert ids == ids_ref
        out[mode] = {
            **memory_info(location / "run.log"),
            "arc_total": len(questions),
            "arc_correct": sum(row["target"] == row["predicted"] for row in questions),
            "arc_matches_fp16": sum(
                a == b for a, b in zip(predictions, prediction_ref, strict=True)
            ),
            "batches": {},
        }
        for batch, rows in data["batches"].items():
            assert len(rows) == 6 and all(
                len(tokens) == 48 for row in rows for tokens in row["tokens"]
            )
            out[mode]["batches"][batch] = {
                "itl_p50_ms": median(t for row in rows for t in row["itl_ms"]),
                "ttft_p50_ms": median(t for row in rows for t in row["ttft_ms"]),
                "output_tps": median(
                    int(batch) * 48 * 1000 / row["wall_ms"] for row in rows
                ),
            }
    return out


def serving_summary(root):
    result = {}
    trace_ref = None
    modes = ["separate", "shared"]
    if (root / "exact" / "results.json.gz").is_file():
        modes.append("exact")
    for mode in modes:
        location = root / mode
        with gzip.open(location / "results.json.gz", "rt") as source:
            rows = json.load(source)
        assert len(rows) == 3 and all(row["int8_pct"] == 100 for row in rows)
        trace = [
            (r["scheduled"], r["input"], r["tokens"])
            for row in rows
            for r in row["responses"]
        ]
        if trace_ref is None:
            trace_ref = trace
        assert trace == trace_ref
        result[mode] = {
            **memory_info(location / "server.log"),
            "long_ttft_p95_ms": [row["long"]["ttft_p95_ms"] for row in rows],
            "preemptions": [row["preemptions"] for row in rows],
            "output_tps": [row["output_tps"] for row in rows],
            "short_goodput_rps": [row["short"]["goodput_rps"] for row in rows],
        }
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--serving-only", action="store_true")
    args = parser.parse_args()
    if args.serving_only:
        result = serving_summary(args.root)
    else:
        result = {
            "model": model_summary(args.root / "model"),
            "serving": serving_summary(args.root / "serving"),
        }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
