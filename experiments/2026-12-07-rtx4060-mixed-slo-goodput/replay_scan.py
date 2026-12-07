import argparse
import asyncio
import gzip
import hashlib
import json
from pathlib import Path

import aiohttp
import replay_mixed
from compare import set_gate
from replay import request


async def run(args):
    url = f"http://127.0.0.1:{args.port}"
    mode = "fp16" if args.arm == "fp16" else "int8-12"
    if args.arm == "separate":
        set_gate(args.directory / "gate.bin", 12)

    cases = [(24, rate, args.seed) for rate in args.rates]
    if args.phase == "discovery":
        cases.append((8, 6, args.seed - 100))
    if args.group == 2:
        cases.reverse()
    elif args.group == 3:
        cases = cases[1:] + cases[:1]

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
        for window, rate, seed in cases:
            replay_mixed.WINDOW = float(window)
            trace = replay_mixed.trace(rate, seed)
            row = await replay_mixed.run_case(
                client, url, args.directory / "heads.bin", rate, seed, mode
            )
            expected_int8 = 0.0 if args.arm == "fp16" else 100.0
            if row["int8_pct"] != expected_int8:
                raise RuntimeError(f"Expected {expected_int8}% INT8, got {row['int8_pct']}%")
            row["arm"] = args.arm
            row["window_s"] = window
            row["trace_sha256"] = hashlib.sha256(json.dumps(trace).encode()).hexdigest()
            rows.append(row)
            temporary = args.directory / "results.json.gz.partial"
            with gzip.open(temporary, "wt", encoding="utf-8") as output:
                json.dump(rows, output)
            temporary.replace(args.directory / "results.json.gz")
            print(
                f"{window}s rate={rate:g} seed_index={seed} "
                f"long={row['long']['slo_met']}/{row['long']['requests']} "
                f"short={row['short']['slo_met']}/{row['short']['requests']} "
                f"preemptions={row['preemptions']}",
                flush=True,
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("phase", choices=("discovery", "confirmation"))
    parser.add_argument("arm", choices=("fp16", "separate", "exact"))
    parser.add_argument("group", type=int, choices=(1, 2, 3))
    parser.add_argument("seed", type=int)
    parser.add_argument("port", type=int)
    parser.add_argument("rates", type=float, nargs="+")
    asyncio.run(run(parser.parse_args()))
