import csv
import json
import sys
from pathlib import Path


def main():
    root = Path(sys.argv[1])
    attribution = json.loads((root / "attribution.json").read_text())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow((
        "run", "scope", "kernel", "median_us", "effective_weight_read_GB_s",
        "whole_trace_gpu_kernel_pct", "fraction_of_read_baseline",
    ))
    for phase, rel_path in (
        ("cupti_initial", "bandwidth.json"),
        ("cupti_repeat", "repeat/bandwidth.json"),
        ("kineto_confirmation", "kineto/bandwidth.json"),
    ):
        results = json.loads((root / rel_path).read_text())
        for batch, scope in (("read", "read_only"), ("1", "batch_1"), ("2", "batch_2")):
            data = results["measurements"][batch]
            if batch == "read":
                kernel = "Triton read_weight_words"
                share = ""
            else:
                tagged = attribution[batch]
                assert tagged["annotation_count"] == tagged["kernels"][0]["count"] == 32
                assert tagged["kernels"][0]["name"] in data["kernel_names"]
                kernel = "cuBLAS GEMV" if batch == "1" else "CUTLASS GEMM"
                share = f"{tagged['lm_head_pct_of_gpu_kernel_time']:.2f}"
            writer.writerow((
                phase, scope, kernel, f"{data['median_us']:.2f}",
                f"{data['weight_bytes_per_second'] / 1e9:.2f}", share,
                f"{data['weight_bytes_per_second'] / results['measurements']['read']['weight_bytes_per_second']:.4f}",
            ))


if __name__ == "__main__":
    main()
