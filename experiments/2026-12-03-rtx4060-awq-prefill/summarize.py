import csv
import json
import sys
from pathlib import Path


def main():
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow([
        "layer", "projection", "m", "k", "n", "path", "median_ms",
        "delta_vs_marlin_pct", "min_paired_delta_pct", "max_paired_delta_pct",
        "peak_extra_mib", "effective_tflops", "max_abs_error",
    ])
    for filename in sys.argv[1:]:
        result = json.loads(Path(filename).read_text())
        for row in result["rows"]:
            baseline = row["paths"]["marlin"]
            for name, path in row["paths"].items():
                paired = [
                    100 * (candidate / base - 1)
                    for candidate, base in zip(
                        path["round_medians_ms"], baseline["round_medians_ms"],
                        strict=True,
                    )
                ]
                writer.writerow([
                    result["layer"], row["projection"], row["m"], row["k"], row["n"],
                    name, round(path["median_ms"], 6),
                    round(100 * (path["median_ms"] / baseline["median_ms"] - 1), 2),
                    round(min(paired), 2), round(max(paired), 2),
                    round(path["peak_extra_bytes"] / 2**20, 3),
                    round(path["effective_tflops"], 2), path["max_abs_error"],
                ])


if __name__ == "__main__":
    main()
