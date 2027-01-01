"""Compare CUDA FP32 and FP16 on a single prepared 262,144-target shard."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

import torch
from compute_profile import positive, rates


def summarize(rows, batch_size, precision):
    expected = 262144 // (128 * batch_size)
    if len(rows) != expected:
        raise ValueError(f"Expected {expected} measurements, got {len(rows)}")
    for step, row in enumerate(rows, 1):
        if (row["step"] != step or row["precision"] != precision
                or row["tokens"] != 128 * batch_size or row["interval_steps"] != 1):
            raise ValueError("Unexpected benchmark configuration")
        if not all(math.isfinite(row[key]) for key in ("loss", "grad_norm", "step_ms")):
            raise ValueError(f"Non-finite measurement at step {step}")
    measured = rows[5:]
    seconds = sum(row["step_ms"] for row in measured) / 1000
    speed = sum(row["tokens"] for row in measured) / seconds
    peak = max(row["cuda_peak_allocated_bytes"] for row in rows) / 2**30
    compute = {}
    if "interval_flops" in measured[0]:
        info = measured[0]
        per_token = sum(r["interval_flops"] for r in measured) / sum(r["tokens"] for r in measured)
        compute = rates(per_token, speed, info["peak_tflops"], info["gpu_count"], info["gpu_cost_per_hour"])
        compute.update(gpu_name=info["gpu_name"], peak_tflops=info["peak_tflops"],
                       gpu_cost_per_hour=info["gpu_cost_per_hour"])
    return dict(batch=batch_size, precision=precision, steps=len(rows), **compute,
                tokens_sec=round(speed, 2), peak_GiB=round(peak, 4),
                mean_loss=round(sum(r["loss"] for r in measured) / len(measured), 5),
                finite=True, throughput_pass=speed >= {8: 4000, 16: 5000}[batch_size],
                memory_pass=peak < 7 if batch_size == 16 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-root", type=Path, required=True)
    parser.add_argument("--gpu-cost-per-hour", type=positive, help="USD per GPU-hour")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("Select a GPU runtime in Colab")
    data = args.storage_root / "data"
    manifest = json.loads((data / "dataset_state.json").read_text())
    if manifest["shard_size"] != 262144 or len(manifest["files"]) != 1:
        parser.error("Use the benchmark-large folder with exactly one 262144-target shard")
    output = args.storage_root / "precision-tests" / uuid4().hex[:12]
    output.mkdir(parents=True)
    print(f"Results: {output}", flush=True)
    results = []
    for bs in (8, 16):
        for precision in ("fp32", "fp16"):
            logs = output / f"{precision}-bs{bs}"
            print(f"Running {precision} batch {bs}", flush=True)
            with tempfile.TemporaryDirectory() as tmp:
                cmd = [sys.executable, "-u", str(Path(__file__).with_name("train.py")),
                       "--device", "cuda", "--precision", precision, "--preset", "500m",
                       "--optimizer", "sgd", "--batch-size", str(bs), "--seq-len", "128",
                       "--log-every", "1", "--metrics", "basic", "--data-dir", str(data),
                       "--metrics-dir", str(logs), "--checkpoint-dir", tmp, "--fresh"]
                if args.gpu_cost_per_hour:
                    cmd.extend(["--gpu-cost-per-hour", str(args.gpu_cost_per_hour)])
                overflows = 0
                started = time.perf_counter()
                with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
                    for line in proc.stdout:
                        if "Gradient overflow" in line:
                            overflows += 1
                        if not line.startswith("step=") or "step=1 " in line:
                            print(line.rstrip(), flush=True)
                if proc.returncode:
                    raise subprocess.CalledProcessError(proc.returncode, cmd)
                wall_seconds = time.perf_counter() - started
            log, = logs.glob("training-*.jsonl")
            result = summarize([json.loads(line) for line in log.read_text().splitlines()], bs, precision)
            result["wall_seconds"] = wall_seconds
            result["wall_tokens_sec"] = 262144 / wall_seconds
            if args.gpu_cost_per_hour:
                result["wall_cost_usd"] = wall_seconds * args.gpu_cost_per_hour / 3600
                result["wall_cost_per_billion_usd"] = result["wall_cost_usd"] * 1e9 / 262144
            result["overflow_retries"] = overflows
            result["stable"] = result["finite"] and not overflows
            if precision == "fp16":
                result["speedup"] = round(result["tokens_sec"] / results[-1]["tokens_sec"], 3)
            results.append(result)
            (output / "report.json").write_text(json.dumps(results, indent=2))
            print(result, flush=True)


if __name__ == "__main__":
    main()
