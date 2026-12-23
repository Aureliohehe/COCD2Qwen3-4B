# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Replay paired synthetic workloads, with independent bounded trace windows."""

import argparse
import asyncio
import json
from pathlib import Path

import aiohttp
from phase1 import REQUESTS, digest, execute, metrics, trace

DISCOVERY = (617, 618, 619, 620, 621, 622)
VALIDATION = (701, 702, 703, 704, 705, 706)
CONFIGURATIONS = ("budget", "threshold", "cadence", "mixed-cap")
SENSITIVITY = {
    "mixed-1.5": (None, 12),
    "mixed-4": (None, 32),
    "pure-prefill": ((1536, 8, 4), 12),
    "pure-decode": ((64, 128, 4), 12),
}


def paired_trace(seed, condition):
    rows = trace(None, seed, REQUESTS)
    if condition == "shortened":
        return [(when, prompt[:64], out) for when, prompt, out in rows]
    return rows


async def profile(client, url, label):
    async with client.post(
        f"{url}/start_profile",
        json={"profile_prefix": label, "max_iterations": 144},
    ) as response:
        response.raise_for_status()


async def replay(client, url, seed, condition, mode):
    case = None
    if condition in SENSITIVITY:
        case, count = SENSITIVITY[condition]
        inputs = trace(case, seed, count)
    else:
        inputs = paired_trace(seed, condition)
    if mode == "profile":
        inputs = inputs[:9]
    label = f"{condition}-{seed}"
    before = await metrics(client, url)
    if mode == "profile":
        await profile(client, url, label)
    try:
        row = await execute(client, url, case, inputs, diagnostics=True)
    finally:
        if mode == "profile":
            async with client.post(f"{url}/stop_profile") as response:
                response.raise_for_status()
    after = await metrics(client, url)
    if mode != "profile":
        for result in row["responses"]:
            if result["server_metrics"] is None:
                raise RuntimeError(
                    "Missing server-side metrics in the final usage chunk"
                )
    row.update(
        seed=seed,
        condition=condition,
        mode=mode,
        label=label,
        trace_sha256=digest(inputs),
        counters={
            key: after[key] - value for key, value in before.items() if key in after
        },
    )
    return row


def schedule(mode, block):
    if mode.startswith("confirm-"):
        seeds = VALIDATION[(block - 1) * 3 : block * 3]
        return [(seed, "long") for seed in seeds] + [
            (seeds[0], condition) for condition in SENSITIVITY
        ]
    seeds = DISCOVERY[:2] if mode == "profile" else DISCOVERY
    schedule = []
    for index, seed in enumerate(seeds):
        conditions = ("long",) if mode in CONFIGURATIONS else ("long", "shortened")
        if index % 2:
            conditions = conditions[::-1]
        schedule.extend((seed, condition) for condition in conditions)
    return schedule


async def run(url, directory, mode, block):
    async with aiohttp.ClientSession(
        timeout=aiohttp.ClientTimeout(total=120),
        connector=aiohttp.TCPConnector(limit=0),
    ) as client:
        for condition in ("long", "shortened"):
            rows = paired_trace(1617, condition)[:3]
            warmup = [(0, prompt, output) for _, prompt, output in rows]
            await execute(client, url, (0, 0, 3), warmup, diagnostics=True)
        with (directory / "trials.jsonl").open("x") as raw:
            for seed, condition in schedule(mode, block):
                row = await replay(client, url, seed, condition, mode)
                print(json.dumps(row, separators=(",", ":")), file=raw, flush=True)
                print(f"{mode} {row['label']} {row['duration_s']:.3f}s", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("base_url")
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "mode",
        choices=(
            "pairs",
            "profile",
            *CONFIGURATIONS,
            "confirm-base",
            "confirm-mixed-cap",
        ),
    )
    parser.add_argument("block", type=int, nargs="?", default=1, choices=(1, 2))
    args = parser.parse_args()
    asyncio.run(run(args.base_url, args.directory, args.mode, args.block))
