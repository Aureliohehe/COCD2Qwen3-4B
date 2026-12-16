"""Evaluate ARC-Challenge on the pinned test split."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import pyarrow.parquet as pq

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

ARC_SHA256 = "62f03257e737aed263f55c6abf87c7bb0028a44a6bdd2a26eb1279eb42c1d1e9"
LETTERS = "ABCD"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("arc", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--int8-head", action="store_true")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if hashlib.sha256(args.arc.read_bytes()).hexdigest() != ARC_SHA256:
        raise ValueError("ARC parquet does not match the pinned SHA-256")
    rows = [
        row
        for row in pq.read_table(args.arc).to_pylist()
        if len(row["choices"]["text"]) == 4
        and row["answerKey"] in row["choices"]["label"]
    ][: args.limit]
    prompts = [
        f"{row['question']}\n"
        + "\n".join(
            f"{letter}. {text}"
            for letter, text in zip(LETTERS, row["choices"]["text"], strict=True)
        )
        + "\nAnswer:"
        for row in rows
    ]

    start = time.monotonic()
    options = {}
    if args.int8_head:
        options["quantization_config"] = {
            "targets": {"lm_head": {"weight": "int8_per_group_128"}}
        }
    llm = LLM(
        model=args.model,
        dtype="float16",
        gpu_memory_utilization=0.64,
        max_model_len=2048,
        max_num_seqs=12,
        seed=0,
        **options,
    )
    params = SamplingParams(
        temperature=0,
        max_tokens=1,
        structured_outputs=StructuredOutputsParams(choice=list(LETTERS)),
    )
    predictions = []
    for row, result in zip(rows, llm.generate(prompts, params), strict=True):
        answer = LETTERS[row["choices"]["label"].index(row["answerKey"])]
        prediction = result.outputs[0].text.strip()
        if prediction not in LETTERS or len(prediction) != 1:
            raise ValueError(
                f"Invalid constrained output for {row['id']}: {prediction!r}"
            )
        predictions.append(
            {"id": row["id"], "answer": answer, "prediction": prediction}
        )
    correct = sum(row["answer"] == row["prediction"] for row in predictions)
    args.output.write_text(
        json.dumps(
            {
                "arc_sha256": ARC_SHA256,
                "model": args.model,
                "int8_head": args.int8_head,
                "correct": correct,
                "total": len(rows),
                "seconds": time.monotonic() - start,
                "predictions": predictions,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
