import argparse
import asyncio
import gzip
import json
import random
from contextlib import suppress
from pathlib import Path
from statistics import mean

import aiohttp
from compare import set_gate
from replay import SLO, metrics, percentile, read_counts, request

WINDOW = 8.0
ROUND_RATES = {1: (2, 4, 6, 8), 2: (8, 6, 4), 3: (6, 4, 8)}
KV_GAUGE = "vllm:kv_cache_usage_perc"
WAITING_GAUGE = "vllm:num_requests_waiting"


def trace(rate, round_index):
    rng = random.Random(617 + round_index)
    arrival = sorted(rng.uniform(0, WINDOW) for _ in range(round(rate * WINDOW)))
    requests = []
    for index, scheduled in enumerate(arrival):
        long_request = index % 3 == 0
        length = rng.randrange(1250, 1801) if long_request else rng.randrange(48, 97)
        requests.append(
            {
                "arrival": scheduled,
                "input": length,
                "output": 96 if long_request else 24,
                "prompt": [rng.randrange(1024, 25104) for _ in range(length)],
            }
        )
    return requests


async def sample_gauges(client, url, stop):
    rows = []
    while not stop.is_set():
        async with client.get(f"{url}/metrics") as response:
            response.raise_for_status()
            values = {KV_GAUGE: [], WAITING_GAUGE: []}
            for line in (await response.text()).splitlines():
                key = line.split("{", 1)[0]
                if key in values:
                    values[key].append(float(line.rsplit(maxsplit=1)[-1]))
            if not all(values.values()):
                raise RuntimeError("Missing KV or waiting gauge")
            rows.append(
                {
                    "time": asyncio.get_running_loop().time(),
                    "kv_used": max(values[KV_GAUGE]),
                    "waiting": sum(values[WAITING_GAUGE]),
                }
            )
        with suppress(TimeoutError):
            await asyncio.wait_for(stop.wait(), timeout=0.5)
    return rows


def class_metrics(responses, workload, duration):
    ttft_max, itl_max = SLO[workload]
    met = sum(r["ttft"] <= ttft_max and mean(r["itl"]) <= itl_max for r in responses)
    return {
        "requests": len(responses),
        "slo_met": met,
        "goodput_rps": met / duration,
        "ttft_p95_ms": 1000 * percentile([r["ttft"] for r in responses], 0.95),
        "itl_p95_ms": 1000
        * percentile([gap for r in responses for gap in r["itl"]], 0.95),
    }


async def run_case(client, url, counts, rate, round_index, mode):
    requests = trace(rate, round_index)
    before = await metrics(client, url)
    old_rows = read_counts(counts)
    stop = asyncio.Event()
    sampler = asyncio.create_task(sample_gauges(client, url, stop))
    start = asyncio.get_running_loop().time()
    try:
        responses = await asyncio.gather(
            *(request(client, url, item, start) for item in requests)
        )
    finally:
        stop.set()
        gauges = await sampler
    duration = max(WINDOW, max(r["last"] for r in responses))
    await asyncio.sleep(0.25)
    after = await metrics(client, url)
    new_rows = read_counts(counts)
    delta = {key: after[key] - before[key] for key in before}
    rows = [end - begin for begin, end in zip(old_rows, new_rows, strict=True)]
    fp16, int8 = rows[:65], rows[65:]
    max_int8 = {"fp16": 0, "int8-8": 8, "int8-12": 12}[mode]
    if delta["queue_count"] != len(responses) or any(value < 0 for value in rows):
        raise RuntimeError("Missing requests or reset routing counter")
    if any(int8[max_int8 + 1 :]) or (max_int8 and any(fp16[: max_int8 + 1])):
        raise RuntimeError(f"Unexpected projection mode for {mode}")
    for gauge in gauges:
        gauge["time"] -= start
    return {
        "round": round_index,
        "mode": mode,
        "offer_rps": rate,
        "duration_s": duration,
        "short": class_metrics(
            [r for r in responses if r["tokens"] == 24], "short", duration
        ),
        "long": class_metrics(
            [r for r in responses if r["tokens"] == 96], "mixed", duration
        ),
        "output_tps": sum(r["tokens"] for r in responses) / duration,
        "mean_queue_ms": 1000 * delta["queue_sum"] / delta["queue_count"],
        "preemptions": int(delta["preemptions"]),
        "int8_pct": 100 * sum(int8) / sum(rows),
        "kv_peak_pct": 100 * max(row["kv_used"] for row in gauges),
        "waiting_peak": max(row["waiting"] for row in gauges),
        "fp16_rows": fp16,
        "int8_rows": int8,
        "gauges": gauges,
        "responses": responses,
    }


async def run(args):
    url = f"http://127.0.0.1:{args.port}"
    modes = ("fp16",) if args.mode == "fp16" else ("int8-8", "int8-12")
    gate = args.directory / "gate.bin"
    counts = args.directory / "heads.bin"
    result = []
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=180),
        connector=aiohttp.TCPConnector(limit=0),
    ) as client:
        for mode in modes:
            if mode != "fp16":
                set_gate(gate, int(mode.split("-")[-1]))
            warmup = trace(1, 1)[:3]
            launch = asyncio.get_running_loop().time()
            await asyncio.gather(
                *(
                    request(client, url, {**item, "arrival": 0}, launch)
                    for item in warmup
                )
            )
        for round_index in args.rounds:
            order = modes if round_index % 2 else modes[::-1]
            for rate in ROUND_RATES[round_index]:
                for mode in order:
                    if mode != "fp16":
                        set_gate(gate, int(mode.split("-")[-1]))
                    row = await run_case(client, url, counts, rate, round_index, mode)
                    result.append(row)
                    with gzip.open(
                        args.directory / "results.json.gz", "wt", encoding="utf-8"
                    ) as output:
                        json.dump(result, output)
                    print(
                        f"round={round_index} rate={rate} mode={mode} "
                        f"long_p95={row['long']['ttft_p95_ms']:.0f}ms "
                        f"short_goodput={row['short']['goodput_rps']:.2f} "
                        f"kv={row['kv_peak_pct']:.0f}% "
                        f"preemptions={row['preemptions']}",
                        flush=True,
                    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("mode", choices=("fp16", "int8"))
    parser.add_argument("rounds", type=int, nargs="+", choices=tuple(ROUND_RATES))
    parser.add_argument("--port", type=int, default=8127)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
