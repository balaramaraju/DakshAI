"""Aggregate complete training JSONL intervals for one trainer invocation."""
import argparse
import json
from pathlib import Path


def summarize(rows, expected_tokens=None):
    if not rows:
        raise ValueError("Empty training log")
    first = rows[0]
    step = first["resumed_after"]
    cursor = first["total_tokens"] - first["tokens"]
    tokens = flops = seconds = 0
    for row in rows:
        if (row["session"] != first["session"] or row["step"] != step + row["interval_steps"]
                or row["total_tokens"] != cursor + row["tokens"]
                or row["interval_seconds"] <= 0):
            raise ValueError("Missing, mixed or invalid training intervals")
        step, cursor = row["step"], row["total_tokens"]
        seconds += row["interval_seconds"]
        tokens += row["tokens"]
        flops += row["interval_flops"]
    if expected_tokens is not None and tokens != expected_tokens:
        raise ValueError(f"Expected {expected_tokens} processed targets, found {tokens}")
    peak = (first["peak_tflops"] or 0) * first["gpu_count"]
    achieved = flops / seconds / 1e12
    return dict(session=first["session"], last_step=step, tokens=tokens,
                training_seconds=seconds, tokens_per_sec=tokens/seconds,
                model_tflops=achieved, mfu_percent=100*achieved/peak if peak else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--expected-tokens", type=int)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.log.read_text(encoding="utf8").splitlines() if line.strip()]
    print(json.dumps(summarize(rows, args.expected_tokens), indent=2))
