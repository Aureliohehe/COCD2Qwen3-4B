import csv
import json
import sys
from pathlib import Path
from statistics import median


def main():
    path = Path(sys.argv[1])
    records = json.loads(path.read_text())
    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow((
        "m", "k", "n", "default_config_k_n_threads", "default_us",
        "fastest_alternative_k_n_threads", "fastest_alternative_us",
        "alternative_paired_median_change_pct", "alternative_rounds_faster",
        "fastest_config_k_n_threads", "fastest_us",
    ))
    for row in records:
        default, *alternatives = row["options"]
        alternative = min(alternatives, key=lambda option: option["median_us"])
        fastest = min(row["options"], key=lambda option: option["median_us"])
        changes = [
            100 * (variant / baseline - 1)
            for baseline, variant in zip(
                default["rounds_us"], alternative["rounds_us"], strict=True
            )
        ]
        fmt_cfg = lambda option: "/".join(map(str, option["actual"]))
        writer.writerow((
            row["m"], row["k"], row["n"], fmt_cfg(default), f"{default['median_us']:.3f}",
            fmt_cfg(alternative), f"{alternative['median_us']:.3f}",
            f"{median(changes):.2f}", sum(change < 0 for change in changes),
            fmt_cfg(fastest), f"{fastest['median_us']:.3f}",
        ))


if __name__ == "__main__":
    main()
