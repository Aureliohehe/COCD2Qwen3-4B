import argparse
import asyncio
import json
from pathlib import Path

import aiohttp
from replay import run_case

RATES_BY_ROUND = (
    (4, 12, 16, 22),
    (22, 16, 12),
    (16, 12, 22),
)


def set_gate(path, threshold):
    with path.open("r+b", buffering=0) as out:
        out.write(bytes([threshold]))


def check_routing(row, threshold):
    if row["server_queue_count"] != row["n"]:
        raise RuntimeError("The queue histogram did not include all requests")
    for mode in ("fp16_rows", "int8_rows"):
        if any(count < 0 for count in row[mode]):
            raise RuntimeError("The routing counters reset during a replay")
    if any(row["fp16_rows"][: threshold + 1]) or any(row["int8_rows"][threshold + 1 :]):
        raise RuntimeError(f"Observed routing does not match the {threshold}-row gate")
    if not sum(row["int8_rows"]):
        raise RuntimeError("No INT8 projections were observed")


async def run(args):
    url = f"http://127.0.0.1:{args.port}"
    gate = args.out / "gate.bin"
    counts = args.out / "heads.bin"
    rows = []
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=120),
        connector=aiohttp.TCPConnector(limit=0),
    ) as client:
        # Warm both head routes before their first measured case.
        for threshold in (8, 12):
            set_gate(gate, threshold)
            row = await run_case(client, url, counts, "short", 16)
            check_routing(row, threshold)
        for round_index, rates in enumerate(RATES_BY_ROUND):
            for rate in rates:
                order = (8, 12) if round_index % 2 == 0 else (12, 8)
                for threshold in order:
                    set_gate(gate, threshold)
                    row = await run_case(client, url, counts, "short", rate)
                    check_routing(row, threshold)
                    row["round"] = round_index + 1
                    row["threshold"] = threshold
                    rows.append(row)
                    (args.out / "results.json").write_text(
                        json.dumps(rows, indent=2) + "\n"
                    )
                    num_int8 = sum(row["int8_rows"])
                    num_fp16 = sum(row["fp16_rows"])
                    print(
                        f"round={round_index + 1} offer={rate} gate={threshold} "
                        f"int8={num_int8 / (num_fp16 + num_int8):.1%} "
                        f"goodput={row['goodput_rps']:.2f} "
                        f"output_tps={row['output_tps']:.1f}",
                        flush=True,
                    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--port", type=int, default=8127)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
