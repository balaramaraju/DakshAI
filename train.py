"""Next-token training on synthetic data or a flat tensor of token IDs."""
import argparse
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import math
import hashlib
import json
from pathlib import Path
from training_metrics import TrainingMetrics
from compute_profile import ModelCompute, add_cost_options, hardware
from evaluation import generate, load_tokenizer, validate

import torch
from torch.nn import functional as F

from model.lm import PRESETS, build_model
from checkpoint import AsyncCheckpoints, CheckpointManager, digest, read_checkpoint, restore_training, save_checkpoint


@contextmanager
def prefetch_batches(source, depth, pin=False):
    """Serialize reads on one worker and refill each slot as it is consumed."""
    if not depth or source is None:
        yield source
        return

    def read():
        item = next(source, None)
        if item is None:
            return None
        batch, number, last = item
        # Copy even contiguous views so queued batches own their storage.
        buf = torch.empty(batch.shape, dtype=batch.dtype, device="cpu", pin_memory=pin)
        return buf.copy_(batch), number, last

    def stream(pool):
        pending = deque(pool.submit(read) for _ in range(depth))
        while pending:
            item = pending.popleft().result()
            if item is None:
                return
            pending.append(pool.submit(read))
            yield item

    pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="batch-reader")
    try:
        yield stream(pool)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
        source.close()


def shard_batches(root, manifest, completed, seq_len, batch_size, vocab, offset=0,
                  limit=None, lookahead=False):
    def load(number):
        entry = manifest["files"][number-1]
        path = root / f"shard_{number:05d}.pt"
        if entry["name"] != path.name or digest(path) != entry["sha256"]:
            raise ValueError(f"Invalid shard: {path}")
        tokens = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if (tokens.shape != (manifest["shard_size"] + 1,) or tokens.dtype != torch.long
                or tokens.min() < 0 or tokens.max() >= vocab):
            raise ValueError(f"Invalid token data in {path}")
        return tokens

    end = limit or len(manifest["files"])
    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="shard-check") as pool:
        upcoming = None
        for number in range(completed + 1, end + 1):
            tokens = upcoming.result() if upcoming else load(number)
            if lookahead and number < end:
                upcoming = pool.submit(load, number + 1)
            yield from windows_for_shard(tokens, number, seq_len, batch_size, offset)
            offset = 0
            del tokens


def windows_for_shard(tokens, number, seq_len, batch_size, offset):
    print(f"Reading shard {number} from target offset {offset}", flush=True)
    full, tail = divmod(len(tokens) - 1, seq_len)
    for i in range(offset // seq_len, full, batch_size):
        stop = min(full, i + batch_size)
        windows = tokens[i * seq_len:stop * seq_len + 1].unfold(0, seq_len + 1, seq_len)
        yield windows, number, stop == full and not tail
    if tail:
        yield tokens[-tail - 1:].unsqueeze(0), number, True


def token_lr(position, total, warmup, peak, floor, schedule):
    """Rate at the end of the upcoming optimizer group, in prediction targets."""
    if warmup and position <= warmup:
        return peak * position / warmup
    if schedule == "constant":
        return peak
    fraction = min(1.0, (position - warmup) / (total - warmup))
    return floor + (peak - floor) * (1 + math.cos(math.pi * fraction)) / 2


class TokenScheduler:
    """The next update's actual size is known only after assembling its microbatches."""
    def __init__(self, optimizer, args):
        self.optimizer = optimizer
        self.args = args
        self.tokens = 0

    def prepare(self, targets):
        a = self.args
        rate = token_lr(self.tokens + targets, a.total_tokens, a.warmup_tokens,
                        a.lr, a.min_lr, a.scheduler)
        for group in self.optimizer.param_groups:
            group["lr"] = rate

    def state_dict(self):
        return {"tokens": self.tokens}

    def load_state_dict(self, state):
        self.tokens = state["tokens"]


def resume_cursor(progress, step, manifest, per_shard, args):
    completed, partial = divmod(step, per_shard)
    size = manifest["shard_size"]
    width = args.seq_len * args.batch_size * args.grad_accum_steps
    offset = min(partial * width, size - size % args.seq_len)
    if (progress["last_completed_shard"] != completed
            or progress.get("token_offset", 0) != offset
            or progress.get("dataset_id") != manifest["id"]
            or progress.get("global_step") != step
            or progress.get("total_tokens", completed * size + offset) != completed * size + offset):
        raise ValueError("Inconsistent checkpoint shard progress")
    if partial and progress.get("shard_sha256") != manifest["files"][completed]["sha256"]:
        raise ValueError("Partially trained shard has changed")
    return completed, offset


def make_optimizer(model, name, lr, weight_decay):
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay,
                               foreach=False)
    # Exclude RMSNorm scales and any future bias vectors from AdamW decay.
    groups = [
        {"params": [p for p in model.parameters() if p.ndim >= 2],
         "weight_decay": weight_decay},
        {"params": [p for p in model.parameters() if p.ndim < 2],
         "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), foreach=False)


def make_scheduler(optimizer, steps, warmup, minimum, schedule):
    """LambdaLR initializes index zero before the first optimizer update."""
    peak = optimizer.param_groups[0]["lr"]
    if not 0 <= warmup < steps or not 0 <= minimum <= peak:
        raise ValueError("Require 0 <= warmup < steps and 0 <= min-lr <= lr")

    def factor(index):
        if index < warmup:
            return (index + 1) / warmup
        if schedule == "constant" or steps == 1:
            return 1.0
        first_peak = max(0, warmup - 1)
        progress = min(1.0, (index - first_peak) / (steps - 1 - first_peak))
        floor = minimum / peak
        return floor + (1 - floor) * (1 + math.cos(math.pi * progress)) / 2

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def native_bf16():
    return torch.cuda.is_bf16_supported(including_emulation=False)


def resolve_precision(device, requested):
    if requested == "fp16" and device != "cuda":
        raise ValueError("FP16 requires CUDA")
    if requested == "bf16" and device == "cuda" and not native_bf16():
        raise ValueError("This GPU lacks native BF16 support. Use fp16 or fp32.")
    if requested != "auto":
        return requested
    if device == "cuda":
        return "bf16" if native_bf16() else "fp16"
    return "auto"


def weight_dtype(device, adam, precision="auto"):
    if adam or precision in ("fp32", "fp16") or (device == "cuda" and not native_bf16()):
        return torch.float32
    return torch.bfloat16


def chunked_backward(model, micro, targets, chunk_size, precision, scaler):
    """Backpropagate one token chunk at a time, then the backbone once."""
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    enabled = precision in ("fp16", "bf16")
    with torch.autocast(micro.device.type, dtype=dtype, enabled=enabled):
        hidden = model.hidden_states(micro[:, :-1]).flatten(0, 1)
    labels = micro[:, 1:].reshape(-1)
    grad = torch.empty_like(hidden)
    loss = torch.zeros((), device=micro.device, dtype=torch.float32)
    for start in range(0, len(labels), chunk_size):
        rows = slice(start, start + chunk_size)
        # Keep the full vocabulary for each token. Detach only at the head
        # boundary so each chunk's logits and loss graph can be freed immediately.
        x = hidden[rows].detach().requires_grad_()
        with torch.autocast(micro.device.type, dtype=dtype, enabled=enabled):
            logits = model.lm_head(x)
        part = F.cross_entropy(logits.float(), labels[rows], reduction="sum") / targets
        del logits
        loss.add_(part.detach())
        (part if scaler is None else scaler.scale(part)).backward()
        grad[rows].copy_(x.grad)
    # grad already includes the optional FP16 scale and whole-group normalization.
    hidden.backward(grad)
    return loss


def train_step(model, optimizer, batch, precision="fp32", scaler=None, loss_chunk_size=0):
    model.train()
    group = [batch] if isinstance(batch, torch.Tensor) else batch
    targets = sum(b.size(0) * (b.size(1) - 1) for b in group)
    amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    for attempt in range(9):
        optimizer.zero_grad(set_to_none=True)
        loss = 0
        for micro in group:
            if loss_chunk_size:
                loss = loss + chunked_backward(model, micro, targets, loss_chunk_size, precision, scaler)
                continue
            with torch.autocast(micro.device.type, dtype=amp_dtype, enabled=precision in ("fp16", "bf16")):
                logits = model(micro[:, :-1])
            part = F.cross_entropy(logits.float().flatten(0, 1), micro[:, 1:].reshape(-1),
                                   reduction="sum") / targets
            del logits
            loss = loss + part.detach()
            (part if scaler is None else scaler.scale(part)).backward()
        if scaler is not None:
            scaler.unscale_(optimizer)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0,
                                             error_if_nonfinite=scaler is None, foreach=False)
        if scaler is None:
            optimizer.step()
        else:
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite FP16 loss. Retry in FP32.")
            if not torch.isfinite(norm):
                # Retry the same targets without advancing the router or LR schedule.
                for layer in model.backbone.layers:
                    layer.moe.counts.zero_()
                scaler.update(new_scale=scaler.get_scale() * scaler.get_backoff_factor())
                print(f"Gradient overflow, retry {attempt+1}, scale={scaler.get_scale()}", flush=True)
                continue
            scaler.step(optimizer)
            scaler.update()
        model.backbone.update_bias()
        return loss.detach(), norm.detach()
    raise FloatingPointError("Repeated FP16 overflow. Retry in FP32.")


def main():
    launch = time.perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="500m")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--steps", type=int, help="Total steps (default 1, inferred for shards)")
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--timing", action="store_true",
                        help="Record shard checkpoint I/O, validation and trainer lifecycle times")
    parser.add_argument("--loss-chunk-size", type=int, default=0,
                        help="Token rows per output projection and cross-entropy chunk (0 = full)")
    parser.add_argument("--prefetch-batches", type=int, default=3,
                        help="Queued shard microbatches (0 disables background reads)")
    parser.add_argument("--eval-every", type=int, default=0)
    parser.add_argument("--eval-batches", type=int, default=20)
    parser.add_argument("--validation-tokens", type=Path)
    parser.add_argument("--sample-every", type=int, default=0)
    parser.add_argument("--sample-prompt", action="append")
    parser.add_argument("--max-new-tokens", type=int, default=32)
    parser.add_argument("--offline", action="store_true", help="Load cached tokenizer for samples")
    parser.add_argument("--optimizer", choices=["sgd", "adamw"], default="sgd")
    parser.add_argument("--lr", type=float, help="Peak LR (AdamW 3e-4, SGD 0.01)")
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--scheduler", choices=["constant", "cosine"])
    parser.add_argument("--warmup-steps", type=int)
    parser.add_argument("--min-lr", type=float, help="Cosine end rate (default 10%% of peak)")
    parser.add_argument("--tokens", help="torch.save file with 1D long token IDs")
    parser.add_argument("--data-dir", type=Path, help="Train sequentially on prepared shards")
    parser.add_argument("--storage-root", type=Path,
                        help="Read ROOT/data and save to ROOT/checkpoints on a local or mounted filesystem")
    parser.add_argument("--checkpoint", type=Path, help="Optional single rolling .ckpt file")
    parser.add_argument("--checkpoint-dir", type=Path, help="Local history directory (latest three)")
    parser.add_argument("--checkpoint-mode", choices=("sync", "async"), default="sync")
    parser.add_argument("--checkpoint-staging-dir", type=Path,
                        help="Local SSD directory for async snapshots (default: OS temp directory)")
    parser.add_argument("--save-every", type=int, help="Save every N updates (default 100, per shard with --data-dir)")
    parser.add_argument("--mirror", help="Copy to a file, onedrive:path.ckpt or s3://bucket/key.ckpt")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", help="Explicit checkpoint file or completed directory")
    source.add_argument("--fresh", "-fresh", action="store_true", help="Ignore existing checkpoints")
    parser.add_argument("--stop-after", type=int, help="Pause at this absolute step and save")
    parser.add_argument("--checkpoint-every-tokens", type=int, help="Shard-mode global target interval")
    parser.add_argument("--checkpoint-interval-only", action="store_true",
                        help="Count intervals from first use, skip shard saves, always save at stop/end")
    parser.add_argument("--benchmark", "--benchmark-steps", nargs="?", type=int, const=100,
                        help="Run N fresh optimizer updates without checkpoint I/O (default 100)")
    parser.add_argument("--benchmark-warmup", type=int, help="Updates omitted from benchmark statistics")
    parser.add_argument("--total-tokens", type=int, help="Global LR schedule horizon across shards")
    parser.add_argument("--warmup-tokens", type=int, help="Linear warmup in prediction targets")
    parser.add_argument("--inspect", action="store_true", help="count parameters only")
    parser.add_argument("--metrics", choices=["basic", "off"], default="basic")
    add_cost_options(parser)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--metrics-dir", type=Path, help="Override metrics output directory")
    args = parser.parse_args()
    if args.loss_chunk_size < 0:
        parser.error("--loss-chunk-size must be nonnegative")
    if args.prefetch_batches < 0:
        parser.error("--prefetch-batches must be nonnegative")
    if args.benchmark is not None:
        if args.benchmark_warmup is None:
            args.benchmark_warmup = min(5, args.benchmark // 10)
        if not 0 <= args.benchmark_warmup < args.benchmark:
            parser.error("Benchmark requires 0 <= warmup < updates")
        if (args.resume or args.checkpoint or args.mirror or args.stop_after is not None
                or args.checkpoint_every_tokens is not None or args.save_every is not None
                or args.steps is not None or args.eval_every or args.sample_every or args.metrics == "off"):
            parser.error("Benchmark sets its own step limit, needs basic metrics and skips checkpointing and evaluation")
        args.fresh = True
    elif args.benchmark_warmup is not None:
        parser.error("--benchmark-warmup requires --benchmark")
    if args.checkpoint_interval_only and args.checkpoint_every_tokens is None:
        parser.error("--checkpoint-interval-only requires --checkpoint-every-tokens")
    if args.checkpoint_every_tokens is not None and args.checkpoint_every_tokens < 1:
        parser.error("--checkpoint-every-tokens must be positive")
    if args.total_tokens is not None:
        if args.warmup_steps is not None:
            parser.error("Use --warmup-tokens with --total-tokens")
        args.warmup_tokens = args.warmup_tokens if args.warmup_tokens is not None else args.total_tokens // 50
        if not 0 <= args.warmup_tokens < args.total_tokens:
            parser.error("Require 0 <= warmup-tokens < total-tokens")
        args.warmup_steps = 0
        args.scheduler = args.scheduler or "cosine"
    elif args.warmup_tokens is not None:
        parser.error("--warmup-tokens requires --total-tokens")
    if min(args.grad_accum_steps, args.eval_batches, args.max_new_tokens) < 1 or min(args.eval_every, args.sample_every) < 0:
        parser.error("Use positive counts and nonnegative evaluation/sample intervals")
    if args.validation_tokens and not args.eval_every:
        parser.error("--validation-tokens requires --eval-every")
    if args.log_every < 1:
        parser.error("--log-every must be positive")
    if args.storage_root is not None:
        if args.data_dir or args.checkpoint_dir:
            parser.error("--storage-root replaces --data-dir and --checkpoint-dir")
        args.data_dir = args.storage_root / "data"
        args.checkpoint_dir = args.storage_root / "checkpoints"
        print(f"Storage root: {args.storage_root.resolve()}", flush=True)
    manifest = None
    if args.checkpoint_mode == "async" and (not args.data_dir or args.benchmark is not None):
        parser.error("Async checkpoints require sequential shard training outside benchmark mode")
    if args.checkpoint_staging_dir and args.checkpoint_mode != "async":
        parser.error("--checkpoint-staging-dir requires --checkpoint-mode async")
    if args.data_dir:
        if (args.tokens or args.steps is not None or args.save_every is not None or
                args.checkpoint or args.mirror):
            parser.error("--data-dir uses local history and one pass with a save after each shard. "
                         "Omit --tokens, --steps, --save-every, --checkpoint and --mirror")
        if min(args.seq_len, args.batch_size) < 1:
            parser.error("Use positive sequence length and batch size")
        manifest_path = args.data_dir / "dataset_state.json"
        if not manifest_path.is_file():
            parser.error(f"Missing {manifest_path}. Check the mount and run prepare_data.py --shard-size first.")
        manifest = json.loads(manifest_path.read_text(encoding="utf8"))
        full, tail = divmod(manifest["shard_size"], args.seq_len)
        micro_per_shard = (full + args.batch_size - 1) // args.batch_size + bool(tail)
        per_shard = math.ceil(micro_per_shard / args.grad_accum_steps)
        args.steps = len(manifest["files"]) * per_shard
        if args.benchmark and args.benchmark > args.steps:
            parser.error("Insufficient prepared shards for that many benchmark updates")
        if args.total_tokens and len(manifest["files"]) * manifest["shard_size"] > args.total_tokens:
            parser.error("The schedule horizon must cover all prepared targets")
        args.scheduler = args.scheduler or "constant"
    elif args.checkpoint_every_tokens or args.total_tokens:
        parser.error("Token intervals and global token schedules require --storage-root or --data-dir")
    if args.benchmark:
        args.steps = args.benchmark
    elif args.steps is None:
        args.steps = 1
    if args.save_every is None:
        args.save_every = 100
    if args.save_every is not None and args.save_every < 1:
        parser.error("--save-every must be positive")
    if args.stop_after is not None and not 1 <= args.stop_after <= args.steps:
        parser.error("--stop-after must be within the planned run")
    if args.checkpoint_dir and (args.checkpoint or args.mirror):
        parser.error("--checkpoint-dir uses local history only. Omit --checkpoint and --mirror")
    if args.mirror:
        args.checkpoint = args.checkpoint or Path("checkpoints/latest.ckpt")
    if args.checkpoint:
        if args.checkpoint.suffix != ".ckpt" or (args.mirror and not args.mirror.endswith(".ckpt")):
            parser.error("Checkpoint and mirror filenames must end in .ckpt")
    adam = args.optimizer == "adamw"
    if args.lr is None:
        args.lr = 3e-4 if adam else 0.01
    if args.weight_decay is None:
        args.weight_decay = 0.1 if adam else 0.0
    args.scheduler = args.scheduler or ("cosine" if adam else "constant")
    if args.warmup_steps is None:
        args.warmup_steps = args.steps // 10 if args.scheduler == "cosine" else 0
    if args.min_lr is not None and args.scheduler == "constant":
        parser.error("--min-lr requires --scheduler cosine")
    if args.min_lr is None:
        args.min_lr = args.lr * 0.1
    if not (0 <= args.warmup_steps < args.steps and 0 <= args.min_lr <= args.lr
            and math.isfinite(args.lr) and 0 <= args.weight_decay < math.inf):
        parser.error("Check warmup (< steps), min-lr (0..lr) and nonnegative weight decay")
    if min(args.steps, args.batch_size, args.seq_len) < 1 or args.seq_len > 4096 or args.lr <= 0:
        parser.error("Use positive steps, batch size and lr, with sequence length 1..4096")
    config = PRESETS[args.preset]
    torch.manual_seed(42)
    meta = build_model(config, "meta", torch.float32)
    count = sum(p.numel() for p in meta.parameters())
    compute = ModelCompute.from_model(meta)
    print(f"{args.preset}: {count:,} parameters", flush=True)
    if args.inspect:
        print(f"Active matmul parameters: {compute.active:,} | "
              f"training FLOPs/token at length {args.seq_len}: {compute.per_token(args.seq_len):,}")
        return
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    try:
        precision = resolve_precision(device, args.precision)
    except ValueError as error:
        parser.error(str(error))
    dtype = weight_dtype(device, adam, precision)
    if device != "cuda" and (args.peak_tflops or args.gpu_cost_per_hour):
        parser.error("GPU peak and rental price require CUDA. Use compute_profile.py for projections.")
    scaler = torch.amp.GradScaler("cuda", init_scale=4096) if precision == "fp16" else None
    if device == "cuda":
        bytes_per_param = 16 if adam else 8 if dtype == torch.float32 else 4
        if torch.cuda.mem_get_info()[0] < bytes_per_param * count:
            parser.error("Insufficient GPU memory for weights, full gradients and optimizer state")
    elif args.preset == "10b" and args.device == "auto":
        parser.error("10b needs a large GPU or explicit --device cpu on a high-memory host")

    vocab = config["vocab_size"]
    validation = None
    if args.eval_every:
        val_path = args.validation_tokens
        if manifest and "validation" in manifest:
            if val_path:
                parser.error("This dataset already has a fixed validation split")
            val_path = args.data_dir / "validation.pt"
            if digest(val_path) != manifest["validation"]["sha256"]:
                parser.error("Validation checksum mismatch")
        if not val_path:
            parser.error("Prepare a new root with --validation-size or provide --validation-tokens")
        if (args.tokens and val_path.resolve() == Path(args.tokens).resolve()) or (
                manifest and any(val_path.resolve() == (args.data_dir / f["name"]).resolve()
                                 for f in manifest["files"])):
            parser.error("Validation file must be separate from training data")
        validation = torch.load(val_path, map_location="cpu", weights_only=True)
        if (validation.ndim != 1 or validation.dtype != torch.long or len(validation) < 2
                or validation.min() < 0 or validation.max() >= vocab):
            parser.error("Invalid validation tokens")
    data = None
    if args.tokens:
        data = torch.load(args.tokens, map_location="cpu", weights_only=True)
        if not isinstance(data, torch.Tensor) or data.ndim != 1 or data.dtype != torch.long:
            parser.error("Expected a flat torch.long tensor")
        if len(data) <= args.seq_len or data.min() < 0 or data.max() >= vocab:
            parser.error("Check token range and provide at least seq_len + 1 IDs")
    print(f"device={device} weights={dtype} precision={precision} optimizer={args.optimizer} "
          f"scheduler={args.scheduler} data={args.data_dir or args.tokens or 'synthetic'}", flush=True)
    settings = {k: getattr(args, k) for k in (
        "preset", "optimizer", "scheduler", "lr", "min_lr", "weight_decay",
        "steps", "warmup_steps", "seq_len", "batch_size", "grad_accum_steps")}
    settings.update(config=config, device=device, tokens=None)
    settings["precision"] = precision
    if data is not None:
        settings["tokens"] = hashlib.sha256(data.contiguous().numpy()).hexdigest()
    run = f"{args.preset}-{args.optimizer}" + ("-synthetic" if data is None else "")
    completed = 0
    if manifest:
        settings["dataset_id"] = manifest["id"]
        settings.update(total_tokens=args.total_tokens, warmup_tokens=args.warmup_tokens)
        if manifest.get("tokenizer_hash"):
            settings["tokenizer_hash"] = manifest["tokenizer_hash"]
        settings["shard_size"] = manifest["shard_size"]
        run = f"{args.preset}-{args.optimizer}-shards-{manifest['id'][:12]}"
    manager = CheckpointManager(args.checkpoint_dir or Path("checkpoints") / run)
    verified = False
    if not args.fresh and not args.resume:
        if args.checkpoint:
            if args.checkpoint.is_file():
                args.resume = str(args.checkpoint)
        else:
            latest = manager.latest()
            if latest:
                args.resume = str(latest)
                verified = True
    start_step = 0
    offset = 0
    interval = args.checkpoint_every_tokens
    origin = 0
    if args.resume:
        state = read_checkpoint(args.resume, settings, verified=verified)
        start_step = state["step"]
        if manifest:
            completed, offset = resume_cursor(state["dataset_state"], start_step, manifest, per_shard, args)
            if args.checkpoint_interval_only:
                cursor = state["dataset_state"]
                origin = completed * manifest["shard_size"] + offset
                if cursor.get("checkpoint_interval") == interval:
                    origin = cursor["checkpoint_origin"]
        print(f"Resuming {args.resume} after step {start_step}", flush=True)
        if start_step >= (args.stop_after or args.steps):
            print("Run already complete for requested range")
            return
        # Reuse loaded CPU tensors instead of allocating a second full model.
        model = build_model(config, "meta", dtype)
        model.load_state_dict(state.pop("model"), assign=True)
        # Nonpersistent MoE counters are absent from state_dict.
        for layer in model.backbone.layers:
            layer.moe.counts = torch.zeros_like(layer.moe.routing_bias, dtype=torch.long)
        if dtype == torch.float32:
            model.float()
        model.to(device)
    else:
        print("Starting fresh", flush=True)
        model = build_model(config, device, dtype)
    optimizer = make_optimizer(model, args.optimizer, args.lr, args.weight_decay)
    scheduler = (TokenScheduler(optimizer, args)
                 if args.total_tokens else make_scheduler(optimizer, args.steps, args.warmup_steps,
                                                         args.min_lr, args.scheduler))
    if args.resume:
        restore_training(state, optimizer, scheduler, scaler)
        del state
    end_step = args.stop_after or args.steps
    source = None
    if manifest:
        source = shard_batches(args.data_dir, manifest, completed, args.seq_len,
                               args.batch_size, vocab, offset, math.ceil(end_step / per_shard),
                               lookahead=bool(args.prefetch_batches))
    directory = args.metrics_dir or (args.storage_root / "metrics" if args.storage_root
                                     else Path("metrics") / run)
    tokenizer = load_tokenizer(args.offline, settings.get("tokenizer_hash")) if args.sample_every else None
    if args.benchmark:
        directory = directory / "benchmarks"
    consumed = (completed * manifest["shard_size"] + offset if manifest else
                start_step * args.batch_size * args.seq_len * args.grad_accum_steps)
    if args.total_tokens and scheduler.tokens != consumed:
        raise ValueError("Scheduler and checkpoint token counts disagree")
    transfers = nullcontext()
    if args.checkpoint_mode == "async":
        import tempfile
        transfers = AsyncCheckpoints(manager, args.checkpoint_staging_dir or tempfile.gettempdir())
    with transfers as uploader, prefetch_batches(source, args.prefetch_batches, device == "cuda") as batches, \
            TrainingMetrics(directory if args.metrics == "basic" else None, args.log_every,
                         device, start_step, consumed, args.preset, args.optimizer) as metrics:
        metrics.info["precision"] = precision
        metrics.info["checkpoint_mode"] = args.checkpoint_mode
        metrics.info["loss_chunk_size"] = args.loss_chunk_size
        metrics.info["prefetch_batches"] = args.prefetch_batches if manifest else 0
        metrics.info["grad_accum_steps"] = args.grad_accum_steps
        if args.metrics == "basic":
            hw = hardware(device, precision, args.peak_tflops)
            metrics.info.update(hw, total_parameters=count, active_matmul_parameters=compute.active,
                                sequence_length=args.seq_len, batch_size=args.batch_size,
                                gpu_cost_per_hour=args.gpu_cost_per_hour)
            print(f"Compute: {compute.active:,} active matmul parameters | "
                  f"{hw['gpu_name'] or 'CPU'} | peak TFLOPS: {hw['peak_tflops'] or 'unknown'}",
                  flush=True)
        micro_step = (completed * micro_per_shard + (start_step % per_shard) * args.grad_accum_steps
                      if manifest else start_step * args.grad_accum_steps)
        if args.benchmark:
            metrics.start_benchmark(args.benchmark_warmup)
        def log_result(kind, result, at_step=None):
            index = step if at_step is None else at_step
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / f"{kind}-{metrics.info['session']}.jsonl").open("a", encoding="utf8") as out:
                print(json.dumps(dict(step=index, **result)), file=out)
            print(f"{kind} step={index} {json.dumps(result)}", flush=True)

        def report_transfer(result):
            if args.timing and result is not None:
                saved_step, stats = result
                log_result("timing", stats, saved_step)

        if args.timing:
            step = start_step
            log_result("timing", dict(event="ready", setup_s=time.perf_counter() - launch))
        for step in range(start_step + 1, end_step + 1):
            if uploader:
                report_transfer(uploader.poll())
            metrics.begin()
            group = []
            for _ in range(args.grad_accum_steps):
                if manifest:
                    batch, number, last = next(batches)
                elif data is None:
                    batch = torch.randint(vocab, (args.batch_size, args.seq_len + 1), device=device)
                else:
                    starts = torch.randint(len(data) - args.seq_len, (args.batch_size, 1))
                    batch = data[starts + torch.arange(args.seq_len + 1)]
                group.append(batch.to(device, non_blocking=bool(manifest and args.prefetch_batches)))
                if manifest and last:
                    break
            targets = sum(b.size(0) * (b.size(1)-1) for b in group)
            if args.total_tokens:
                scheduler.prepare(targets)
            lr = optimizer.param_groups[0]["lr"]
            loss, norm = train_step(model, optimizer, group[0] if len(group) == 1 else group,
                                    precision, scaler, args.loss_chunk_size)
            if args.total_tokens:
                scheduler.tokens += targets
            else:
                scheduler.step()
            micro_step += len(group)
            metrics.info["micro_step"] = micro_step
            since_origin = consumed - origin
            crossed = interval and (since_origin + targets) // interval > since_origin // interval
            consumed += targets
            if manifest:
                scheduled = (last and not args.checkpoint_interval_only) or crossed
            else:
                scheduled = step % args.save_every == 0
            boundary = step == end_step or scheduled
            evaluate = args.eval_every and (step % args.eval_every == 0 or step == end_step)
            sample = args.sample_every and (step % args.sample_every == 0 or step == end_step)
            metrics.record(step, loss, norm, lr, targets,
                           number if manifest else None, bool(boundary or evaluate or sample or step == args.benchmark_warmup),
                           flops=compute.group_flops(group) if args.metrics == "basic" else 0)
            if args.benchmark:
                continue
            if manifest:
                if boundary:
                    done, cursor = divmod(consumed, manifest["shard_size"])
                    progress = dict(dataset_id=manifest["id"], last_completed_shard=done,
                                    next_shard=done + 1, global_step=step, token_offset=cursor,
                                    total_tokens=consumed, shard_sha256=manifest["files"][number-1]["sha256"])
                    if args.checkpoint_interval_only:
                        progress.update(checkpoint_interval=interval, checkpoint_origin=origin)
                    if uploader:
                        previous, stage = uploader.save(model, optimizer, scheduler, step,
                                                        settings, progress, scaler)
                        report_transfer(previous)
                        if args.timing:
                            log_result("timing", stage)
                    else:
                        timing = {} if args.timing else None
                        manager.save(model, optimizer, scheduler, step, settings, progress,
                                     scaler=scaler, timing=timing)
                        if args.timing:
                            log_result("timing", dict(event="checkpoint", **timing))
            elif boundary:
                if args.checkpoint:
                    save_checkpoint(args.checkpoint, args.mirror, model, optimizer,
                                    scheduler, step, settings, scaler=scaler)
                else:
                    manager.save(model, optimizer, scheduler, step, settings, scaler=scaler)
            if evaluate:
                eval_start = time.perf_counter()
                log_result("validation", validate(model, validation, args.seq_len, args.batch_size,
                                                  args.eval_batches, precision, args.loss_chunk_size))
                if args.timing:
                    log_result("timing", dict(event="validation", validation_s=time.perf_counter()-eval_start))
            if sample:
                for prompt in args.sample_prompt or ["The solar system consists of", "Water is important because"]:
                    text = generate(model, tokenizer, prompt, max_new_tokens=args.max_new_tokens,
                                    greedy=True, precision=precision)
                    log_result("samples", dict(prompt=prompt, text=text))
        if args.benchmark:
            metrics.finish_benchmark()
        if uploader:
            drain = time.perf_counter()
            report_transfer(uploader.wait())
            if args.timing:
                log_result("timing", dict(event="checkpoint_drain", wait_s=time.perf_counter()-drain))
        cleanup = time.perf_counter()
    if args.timing:
        log_result("timing", dict(event="cleanup", cleanup_s=time.perf_counter()-cleanup,
                                  main_s=time.perf_counter()-launch, unix_time=time.time()))


if __name__ == "__main__":
    main()
