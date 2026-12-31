"""Compare CUDA FP32 and FP16 on a single prepared 262,144-target shard."""
import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
from uuid import uuid4

import torch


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
    return dict(batch=batch_size, precision=precision, steps=len(rows),
                tokens_sec=round(speed, 2), peak_GiB=round(peak, 4),
                mean_loss=round(sum(r["loss"] for r in measured) / len(measured), 5),
                finite=True, throughput_pass=speed >= {8: 4000, 16: 5000}[batch_size],
                memory_pass=peak < 7 if batch_size == 16 else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--storage-root", type=Path, required=True)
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
                overflows = 0
                with subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True) as proc:
                    for line in proc.stdout:
                        if "Gradient overflow" in line:
                            overflows += 1
                        if not line.startswith("step=") or "step=1 " in line:
                            print(line.rstrip(), flush=True)
                if proc.returncode:
                    raise subprocess.CalledProcessError(proc.returncode, cmd)
            log, = logs.glob("training-*.jsonl")
            result = summarize([json.loads(line) for line in log.read_text().splitlines()], bs, precision)
            result["overflow_retries"] = overflows
            result["stable"] = result["finite"] and not overflows
            if precision == "fp16":
                result["speedup"] = round(result["tokens_sec"] / results[-1]["tokens_sec"], 3)
            results.append(result)
            (output / "report.json").write_text(json.dumps(results, indent=2))
            print(result, flush=True)


if __name__ == "__main__":
    main()
