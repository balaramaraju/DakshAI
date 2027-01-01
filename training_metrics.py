"""Interval statistics on the training device and a bounded CPU-only JSONL writer."""
from datetime import datetime, timezone
import json
import queue
import threading
import time
from uuid import uuid4
import warnings

import torch
from compute_profile import rates

try:
    import psutil
except ImportError:
    psutil = None


class TrainingMetrics:
    def __init__(self, directory, interval, device, start_step, total_tokens, preset, optimizer):
        self.directory = directory
        self.interval = interval
        self.device = device
        self.total_tokens = total_tokens
        self.previous = start_step
        self.tokens = 0
        self.flops = 0
        self.pending = queue.Queue(maxsize=128)
        session = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid4().hex[:10]
        self.info = dict(session=session, resumed_after=start_step, preset=preset,
                         optimizer=optimizer, device=device)
        self.process = psutil.Process() if psutil else None
        self.thread = threading.Thread(target=self._write, daemon=True)

    def __enter__(self):
        if self.directory is not None:
            self.sums = torch.zeros(2, device=self.device, dtype=torch.float32)
            self.thread.start()
        return self

    def _write(self):
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
            path = self.directory / f"training-{self.info['session']}.jsonl"
            with path.open("x", encoding="utf8") as output:
                print(f"Metrics: {path}", flush=True)
                deadline = time.monotonic() + 30
                while True:
                    try:
                        event = self.pending.get(timeout=max(0, deadline - time.monotonic()))
                    except queue.Empty:
                        output.flush()
                        deadline = time.monotonic() + 30
                        continue
                    if event is None:
                        break
                    row, boundary = event
                    output.write(json.dumps(row, allow_nan=False) + "\n")
                    if boundary or time.monotonic() >= deadline:
                        output.flush()
                        deadline = time.monotonic() + 30
        except (OSError, ValueError) as exc:
            warnings.warn(f"Metrics logging stopped: {exc}")

    def __exit__(self, *exc):
        if self.directory is not None:
            while self.thread.is_alive():
                try:
                    self.pending.put(None, timeout=0.2)
                    break
                except queue.Full:
                    continue
            self.thread.join()

    def begin(self):
        if self.directory is not None and self.tokens == 0:
            self.started = time.perf_counter()

    def record(self, step, loss, norm, lr, targets, shard, boundary, flops=0):
        if self.directory is None:
            return
        self.sums[0].add_(loss.detach(), alpha=targets)
        self.sums[1].add_(norm.detach())
        self.tokens += targets
        self.flops += flops
        self.total_tokens += targets
        count = step - self.previous
        if count < self.interval and not boundary:
            return
        # Only one device-to-host transfer per reporting window.
        loss_sum, norm_sum = self.sums.tolist()
        elapsed = max(time.perf_counter() - self.started, 1e-9)
        row = dict(**self.info, utc=datetime.now(timezone.utc).isoformat(),
                   step=step, shard=shard, interval_steps=count, lr=lr,
                   loss=loss_sum / self.tokens, grad_norm=norm_sum / count,
                   tokens=self.tokens, total_tokens=self.total_tokens,
                   tokens_per_sec=self.tokens / elapsed, step_ms=elapsed * 1000 / count,
                   cpu_rss_bytes=self.process.memory_info().rss if self.process else None)
        if self.device == "cuda":
            row.update(cuda_allocated_bytes=torch.cuda.memory_allocated(),
                       cuda_reserved_bytes=torch.cuda.memory_reserved(),
                       cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated())
        extra = ""
        if self.flops:
            row.update(interval_flops=self.flops, interval_seconds=elapsed,
                       **rates(self.flops / self.tokens, row["tokens_per_sec"],
                               row["peak_tflops"], row["gpu_count"], row["gpu_cost_per_hour"]))
            extra = f" model_TFLOPS={row['achieved_tflops']:.3f}"
            if row["mfu_percent"] is not None:
                extra += f" MFU={row['mfu_percent']:.2f}%"
            if row["cost_per_billion_usd"] is not None:
                extra += f" USD/1B={row['cost_per_billion_usd']:.2f}"
        print(f"step={step} loss={row['loss']:.4f} lr={lr:.6g} "
              f"grad={row['grad_norm']:.3f} tokens/s={row['tokens_per_sec']:.1f} "
              f"ms/step={row['step_ms']:.1f} total_tokens={self.total_tokens}{extra}", flush=True)
        try:
            self.pending.put_nowait((row, boundary))
        except queue.Full:
            warnings.warn("Metrics queue full. Dropped an interval to keep training moving.")
        self.previous = step
        self.flops = 0
        self.tokens = 0
        self.sums.zero_()
