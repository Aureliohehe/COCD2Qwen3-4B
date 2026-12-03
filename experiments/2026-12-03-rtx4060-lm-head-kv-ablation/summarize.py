import csv
import gzip
import json
import re
import sys
from pathlib import Path

ARMS = {"fp16-full": 14848, "fp16-limited": 11776, "int8-limited": 11776}


def requests(row):
    return [(r["scheduled"], r["input"], r["tokens"]) for r in row["responses"]]


def main():
    source = Path(sys.argv[1])
    groups = {}
    for arm, expected in ARMS.items():
        folder = source / arm
        log = (folder / "server.log").read_text()
        capacity = re.search(r"GPU KV cache size: ([\d,]+) tokens", log)
        assert capacity and int(capacity[1].replace(",", "")) == expected
        with gzip.open(folder / "results.json.gz", "rt", encoding="utf-8") as raw:
            rows = json.load(raw)
        assert sorted(row["round"] for row in rows) == [1, 2, 3]
        for row in rows:
            assert row["offer_rps"] == 6 and len(row["responses"]) == 48
            assert row["int8_pct"] == (100 if arm == "int8-limited" else 0)
            groups.setdefault(row["round"], {})[arm] = row

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(
        ("round", "arm", "kv_tokens", "long_p95_ms", "preemptions", "output_tps")
    )
    for index, pair in sorted(groups.items()):
        assert all(
            requests(row) == requests(pair["fp16-full"]) for row in pair.values()
        )
        for arm, capacity in ARMS.items():
            row = pair[arm]
            writer.writerow(
                (
                    index,
                    arm,
                    capacity,
                    row["long"]["ttft_p95_ms"],
                    row["preemptions"],
                    row["output_tps"],
                )
            )


if __name__ == "__main__":
    main()
