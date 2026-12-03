import argparse
import asyncio
import gzip
import json
from pathlib import Path

import aiohttp
from compare import set_gate
from replay import request
from replay_mixed import run_case, trace


async def run(args):
    url = "http://127.0.0.1:8127"
    if args.mode == "int8-12":
        set_gate(args.directory / "gate.bin", 12)
    result = []
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=150),
        connector=aiohttp.TCPConnector(limit=0),
    ) as client:
        launch = asyncio.get_running_loop().time()
        await asyncio.gather(
            *(
                request(client, url, {**item, "arrival": 0}, launch)
                for item in trace(1, 1)[:3]
            )
        )
        for index in (1, 2, 3):
            row = await run_case(
                client, url, args.directory / "heads.bin", 6, index, args.mode
            )
            result.append(row)
            with gzip.open(
                args.directory / "results.json.gz", "wt", encoding="utf-8"
            ) as out:
                json.dump(result, out)
            print(
                f"round={index} long_ttft_p95_ms={row['long']['ttft_p95_ms']:.0f} "
                f"preemptions={row['preemptions']} output_tps={row['output_tps']:.1f}",
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("mode", choices=("fp16", "int8-12"))
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
