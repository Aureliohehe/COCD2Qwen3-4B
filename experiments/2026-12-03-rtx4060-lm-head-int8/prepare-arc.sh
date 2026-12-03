#!/usr/bin/env bash
set -euo pipefail
out=$1
venv=${VLLM_BENCH_ENV:-/root/.venvs/vllm}
mkdir -p "$out"
cd "$out"
revision=210d026faf9955653af8916fad021475a3f00453
curl -fsSL --retry 2 --max-time 60 \
  "https://huggingface.co/datasets/allenai/ai2_arc/resolve/$revision/ARC-Challenge/test-00000-of-00001.parquet" \
  -o arc-test.parquet
printf '%s\n' '62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9  arc-test.parquet' | sha256sum -c
uv run --no-project --with pyarrow==26.0.1 --python "$venv/bin/python" python -c '
import json
import random

import pyarrow.parquet as pq

rows = [
    row for row in pq.read_table("arc-test.parquet").to_pylist()
    if len(row["choices"]["text"]) == 4 and row["answerKey"] in row["choices"]["label"]
]
print(json.dumps(random.Random(0).sample(rows, 128)))
' > arc-sample.json
