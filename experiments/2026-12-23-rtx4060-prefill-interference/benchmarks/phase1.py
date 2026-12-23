# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Token-exact streaming baseline using the archive's /v1/completions protocol."""

import argparse
import asyncio
import hashlib
import json
import random
import time
from pathlib import Path

import aiohttp

SEEDS = (617, 618, 619)
REQUESTS = 24
MIX_WINDOW = 8
# (prompt length, output length, closed-loop concurrency)
CASES = {
    "prefill-128-c1": (128, 8, 1),
    "prefill-1024-c1": (1024, 8, 1),
    "prefill-3072-c1": (3072, 8, 1),
    "prefill-1024-c4": (1024, 8, 4),
    "decode-32-c1": (64, 32, 1),
    "decode-128-c1": (64, 128, 1),
    "decode-128-c4": (64, 128, 4),
    "decode-128-c8": (64, 128, 8),
    "mixed-3rps": None,
}


def trace(case, seed, count):
    rng = random.Random(seed)
    arrivals = (
        sorted(random.Random(seed + 1000).sample(range(8000), count))
        if case is None
        else [0] * count
    )
    rows = []
    for index, arrival_ms in enumerate(arrivals):
        if case is None:
            length, output = (1536, 96) if index % 3 == 0 else (64, 32)
        else:
            length, output, _ = case
        prompt = [rng.randrange(1024, 25104) for _ in range(length)]
        rows.append((arrival_ms / 1000, prompt, output))
    return rows


def digest(tokens):
    return hashlib.sha256(json.dumps(tokens).encode()).hexdigest()


async def request(client, url, item, start, *, diagnostics=False):
    arrival, prompt, output_len = item
    await asyncio.sleep(max(0, start + arrival - time.perf_counter()))
    sent = time.perf_counter()
    stamps, chunk_sizes, tokens = [], [], []
    stream_metrics = None
    async with client.post(
        f"{url}/v1/completions",
        json={
            "model": "qwen3",
            "prompt": prompt,
            "temperature": 0,
            "top_p": 1,
            "max_tokens": output_len,
            "ignore_eos": True,
            "stream": True,
            "return_token_ids": True,
            **({"stream_options": {"include_usage": True}} if diagnostics else {}),
        },
    ) as response:
        response.raise_for_status()
        async for line in response.content:
            if line.startswith(b"data: ") and line.strip() != b"data: [DONE]":
                chunk = json.loads(line[6:])
                if diagnostics and chunk.get("metrics"):
                    stream_metrics = chunk["metrics"]
                choices = chunk["choices"]
                ids = choices[0].get("token_ids") if choices else None
                if ids:
                    stamps.append(time.perf_counter() - sent)
                    chunk_sizes.append(len(ids))
                    tokens.extend(ids)
    if len(tokens) != output_len:
        raise RuntimeError(
            f"Expected {output_len} output tokens, received {len(tokens)}"
        )
    return {
        "input_tokens": len(prompt),
        "output_tokens": len(tokens),
        "input_sha256": digest(prompt),
        "output_sha256": digest(tokens),
        "arrival_s": arrival,
        "sent_s": sent - start,
        "chunk_times_s": stamps,
        "chunk_sizes": chunk_sizes,
        **(
            {"server_metrics": stream_metrics, "token_ids": tokens}
            if diagnostics
            else {}
        ),
    }


async def metrics(client, url):
    prefixes = (
        "vllm:num_preemptions_total",
        "vllm:request_queue_time_seconds_count",
        "vllm:request_queue_time_seconds_sum",
    )
    async with client.get(f"{url}/metrics") as response:
        response.raise_for_status()
        text = await response.text()
    totals = {}
    for line in text.splitlines():
        for key in prefixes:
            if line.startswith((key + "{", key + " ")):
                totals[key] = totals.get(key, 0.0) + float(line.rsplit(maxsplit=1)[1])
    return totals


async def execute(client, url, case, rows, *, diagnostics=False):
    window = 0 if case else MIX_WINDOW
    concurrency = asyncio.Semaphore(case[2] if case else len(rows))

    async def limited(item):
        async with concurrency:
            return await request(client, url, item, begin, diagnostics=diagnostics)

    unix = time.time()
    begin = time.perf_counter()
    responses = await asyncio.gather(*(limited(item) for item in rows))
    duration = max(
        window,
        max(row["sent_s"] + row["chunk_times_s"][-1] for row in responses),
    )
    return {
        "start_epoch_s": unix,
        "duration_s": duration,
        "responses": responses,
    }


async def run(url, directory):
    with (directory / "trials.jsonl").open("x") as raw:
        async with aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=120),
            connector=aiohttp.TCPConnector(limit=0),
        ) as client:
            for name, case in CASES.items():
                warmup = trace(case, 1617, case[2] if case else 3)
                if case is None:
                    warmup = [(0, prompt, length) for _, prompt, length in warmup]
                    await execute(client, url, (0, 0, 3), warmup)
                else:
                    await execute(client, url, case, warmup)
                print(f"warmup {name} ({len(warmup)} requests)", flush=True)

            for run_index, seed in enumerate(SEEDS):
                order = list(CASES)
                random.Random(seed + 2000).shuffle(order)
                for name in order:
                    case = CASES[name]
                    before = await metrics(client, url)
                    row = await execute(client, url, case, trace(case, seed, REQUESTS))
                    after = await metrics(client, url)
                    row.update(
                        case=name,
                        round=run_index + 1,
                        seed=seed,
                        counters={
                            key: after[key] - value
                            for key, value in before.items()
                            if key in after
                        },
                    )
                    print(json.dumps(row, separators=(",", ":")), file=raw, flush=True)
                    print(
                        f"{name} round={run_index + 1} n={REQUESTS}"
                        f" duration={row['duration_s']:.3f}s",
                        flush=True,
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    asyncio.run(run(args.base_url, args.directory))
