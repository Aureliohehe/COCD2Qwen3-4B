import argparse
import asyncio
import gzip
import hashlib
import json
from pathlib import Path

import aiohttp
import replay_mixed
from replay import request


async def run(args):
    url = f"http://127.0.0.1:{args.port}"
    seeds = range(401 + (args.block - 1) * 3, 404 + (args.block - 1) * 3)
    cases = [
        (rate, seed)
        for seed in seeds
        for rate in ((3, 1.5) if seed % 2 == 0 else (1.5, 3))
    ]

    rows = []
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=180),
        connector=aiohttp.TCPConnector(limit=0),
    ) as client:
        replay_mixed.WINDOW = 8.0
        start = asyncio.get_running_loop().time()
        await asyncio.gather(
            *(request(client, url, {**item, "arrival": 0}, start)
              for item in replay_mixed.trace(1, 0)[:3])
        )
        replay_mixed.WINDOW = 24.0
        for rate, seed in cases:
            trace = replay_mixed.trace(rate, seed)
            row = await replay_mixed.run_case(
                client, url, args.directory / "heads.bin", rate, seed, "int8-12" if args.mode == "exact" else "fp16"
            )
            expected_int8_pct = 100 if args.mode == "exact" else 0
            if row["int8_pct"] != expected_int8_pct:
                raise RuntimeError(f"Expected {expected_int8_pct}% INT8, got {row['int8_pct']}%")
            row["budget"] = 512
            row["mode"] = args.mode
            row["window_s"] = 24
            row["trace_sha256"] = hashlib.sha256(json.dumps(trace).encode()).hexdigest()
            rows.append(row)
            temporary = args.directory / "results.json.gz.partial"
            with gzip.open(temporary, "wt", encoding="utf-8") as output:
                json.dump(rows, output)
            temporary.replace(args.directory / "results.json.gz")
            print(
                f"rate={rate:g} seed_index={seed} "
                f"long={row['long']['slo_met']}/{row['long']['requests']} "
                f"short={row['short']['slo_met']}/{row['short']['requests']} "
                f"preemptions={row['preemptions']}",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("block", type=int, choices=(1, 2))
    parser.add_argument("mode", choices=("fp16", "exact"))
    parser.add_argument("port", type=int)
    asyncio.run(run(parser.parse_args()))
