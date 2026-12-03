import argparse
import asyncio
import json
import random
import struct
from pathlib import Path

import aiohttp

# TTFT and average inter-token latency, in seconds.
SLO = {"short": (0.30, 0.045), "mixed": (1.50, 0.075)}
RATES = {"short": (4, 12, 22), "mixed": (1.5, 4, 8)}
WINDOW = 6
QUEUE = "vllm:request_queue_time_seconds"


def trace(workload, rate):
    rng = random.Random(617)
    count = round(rate * WINDOW)
    arrival = sorted(rng.uniform(0, WINDOW) for _ in range(count))
    requests = []
    for index, scheduled in enumerate(arrival):
        long_request = workload == "mixed" and index % 3 == 0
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


def read_counts(path):
    return struct.unpack("<130Q", path.read_bytes())


async def metrics(client, url):
    async with client.get(f"{url}/metrics") as response:
        response.raise_for_status()
        lines = (await response.text()).splitlines()
    values = {"preemptions": 0.0, "queue_sum": 0.0, "queue_count": 0.0}
    mapping = {
        "vllm:num_preemptions_total": "preemptions",
        f"{QUEUE}_sum": "queue_sum",
        f"{QUEUE}_count": "queue_count",
    }
    for line in lines:
        if line.startswith("#") or not line:
            continue
        metric, _, value = line.partition(" ")
        key = metric.split("{", 1)[0]
        if key in mapping:
            values[mapping[key]] += float(value)
    return values


async def request(client, url, item, start):
    wait = start + item["arrival"] - asyncio.get_running_loop().time()
    if wait > 0:
        await asyncio.sleep(wait)
    sent = asyncio.get_running_loop().time()
    times = []
    async with client.post(
        f"{url}/v1/completions",
        json={
            "model": "qwen3",
            "prompt": item["prompt"],
            "temperature": 0,
            "max_tokens": item["output"],
            "ignore_eos": True,
            "stream": True,
            "return_token_ids": True,
        },
    ) as response:
        if response.status != 200:
            raise RuntimeError(f"{response.status} {await response.text()}")
        async for line in response.content:
            if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                continue
            chunk = json.loads(line[6:])
            choices = chunk["choices"]
            if choices:
                ids = choices[0].get("token_ids", [])
                if ids:
                    times.extend([asyncio.get_running_loop().time()] * len(ids))
    if len(times) != item["output"]:
        raise RuntimeError(f"Expected {item['output']} tokens, got {len(times)}")
    return {
        "sent": sent - start,
        "scheduled": item["arrival"],
        "input": item["input"],
        "tokens": len(times),
        "last": times[-1] - start,
        "ttft": times[0] - sent,
        "itl": [after - before for before, after in zip(times, times[1:])],
    }


def percentile(values, p):
    return sorted(values)[min(len(values) - 1, int(p * len(values)))]


async def run_case(client, url, counts, workload, rate):
    requests = trace(workload, rate)
    before = await metrics(client, url)
    heads_before = read_counts(counts)
    start = asyncio.get_running_loop().time()
    responses = await asyncio.gather(
        *(request(client, url, item, start) for item in requests)
    )
    duration = max(WINDOW, max(r["last"] for r in responses))
    await asyncio.sleep(0.25)
    after = await metrics(client, url)
    heads_after = read_counts(counts)
    delta = {key: after[key] - before[key] for key in before}
    distribution = [
        end - begin for begin, end in zip(heads_before, heads_after, strict=True)
    ]
    ttft_max, itl_max = SLO[workload]
    successful = [
        r
        for r in responses
        if r["ttft"] <= ttft_max and sum(r["itl"]) / len(r["itl"]) <= itl_max
    ]
    return {
        "workload": workload,
        "offer_rps": rate,
        "n": len(responses),
        "window_s": WINDOW,
        "drained_duration_s": duration,
        "goodput_rps": len(successful) / duration,
        "slo_met": len(successful),
        "throughput_rps": len(responses) / duration,
        "output_tps": sum(r["tokens"] for r in responses) / duration,
        "ttft_p95_ms": 1000 * percentile([r["ttft"] for r in responses], 0.95),
        "itl_p95_ms": 1000 * percentile([x for r in responses for x in r["itl"]], 0.95),
        "queue_mean_ms": 1000 * delta["queue_sum"] / delta["queue_count"]
        if delta["queue_count"]
        else None,
        "server_queue_count": int(delta["queue_count"]),
        "preemptions": int(delta["preemptions"]),
        "fp16_rows": distribution[:65],
        "int8_rows": distribution[65:],
        "responses": responses,
    }


async def run(args):
    url = f"http://127.0.0.1:{args.port}"
    cases = [(name, rate) for name, rates in RATES.items() for rate in rates]
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=150),
        connector=aiohttp.TCPConnector(limit=0),
    ) as client:
        # Warm each request mix outside the measured cases.
        for workload in RATES:
            warmup = trace(workload, 1)
            launch = asyncio.get_running_loop().time()
            await asyncio.gather(
                *(
                    request(client, url, {**item, "arrival": 0}, launch)
                    for item in warmup
                )
            )
        rows = []
        for workload, rate in cases:
            row = await run_case(
                client, url, args.directory / "heads.bin", workload, rate
            )
            rows.append(row)
            (args.directory / "results.json").write_text(
                json.dumps(rows, indent=2) + "\n"
            )
            print(
                {
                    key: row[key]
                    for key in (
                        "workload",
                        "offer_rps",
                        "goodput_rps",
                        "ttft_p95_ms",
                        "queue_mean_ms",
                        "preemptions",
                    )
                },
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--port", type=int, default=8127)
    asyncio.run(run(parser.parse_args()))


if __name__ == "__main__":
    main()
