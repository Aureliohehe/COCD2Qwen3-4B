import gzip
import json
import sys
from collections import defaultdict
from itertools import pairwise
from pathlib import Path


rates = defaultdict(lambda: [0, 0])
for path in Path(sys.argv[1]).glob("discovery/group-*/*/results.json.gz"):
    with gzip.open(path, "rt", encoding="utf-8") as source:
        for row in json.load(source):
            if row["window_s"] != 24:
                continue
            totals = rates[row["offer_rps"]]
            for request_class in ("short", "long"):
                totals[0] += row[request_class]["slo_met"]
                totals[1] += row[request_class]["requests"]

if sorted(rates) != [1.5, 3, 4.5, 6] or any(
    total != 9 * rate * 24 for rate, (_, total) in rates.items()
):
    raise RuntimeError("Discovery must contain three complete groups with three arms each")

def drop(interval):
    low, high = interval
    return rates[low][0] / rates[low][1] - rates[high][0] / rates[high][1]


print(*max(pairwise(sorted(rates)), key=drop))
