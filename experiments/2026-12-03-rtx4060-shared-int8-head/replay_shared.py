import asyncio
import gzip
import json
import sys
from pathlib import Path

import aiohttp
from compare import set_gate
from replay import request
from replay_mixed import run_case, trace

URL = "http://127.0.0.1:8127"


async def main():
    out = Path(sys.argv[1])
    gate = out / "gate.bin"
    if gate.exists():
        set_gate(gate, 12)
    result = []
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=150),
        connector=aiohttp.TCPConnector(limit=0),
    ) as client:
        start = asyncio.get_running_loop().time()
        await asyncio.gather(
            *(
                request(client, URL, {**item, "arrival": 0}, start)
                for item in trace(1, 1)[:3]
            )
        )
        for round_index in (1, 2, 3):
            row = await run_case(
                client, URL, out / "heads.bin", 6, round_index, "int8-12"
            )
            assert row["int8_pct"] == 100.0
            result.append(row)
            with gzip.open(out / "results.json.gz", "wt") as target:
                json.dump(result, target)
            print(
                round_index, row["preemptions"], row["long"]["ttft_p95_ms"], flush=True
            )


if __name__ == "__main__":
    asyncio.run(main())
