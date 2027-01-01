"""Next-token training on synthetic data or a flat tensor of token IDs."""
import argparse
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
from checkpoint import CheckpointManager, digest, read_checkpoint, restore_training, save_checkpoint


def shard_batches(root, manifest, completed, seq_len, batch_size, vocab):
    for number, entry in enumerate(manifest["files"][completed:], start=completed + 1):
        path = root / f"shard_{number:05d}.pt"
        if entry["name"] != path.name or digest(path) != entry["sha256"]:
            raise ValueError(f"Invalid shard: {path}")
        tokens = torch.load(path, map_location="cpu", weights_only=True)
        if (tokens.shape != (manifest["shard_size"] + 1,) or tokens.dtype != torch.long
                or tokens.min() < 0 or tokens.max() >= vocab):
            raise ValueError(f"Invalid token data in {path}")
        print(f"Training shard {number}: {path}", flush=True)
        full, tail = divmod(len(tokens) - 1, seq_len)
        for i in range(0, full, batch_size):
            stop = min(full, i + batch_size)
            windows = tokens[i * seq_len:stop * seq_len + 1].unfold(0, seq_len + 1, seq_len)
            yield windows, number, stop == full and not tail
        if tail:
            yield tokens[-tail - 1:].unsqueeze(0), number, True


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


def train_step(model, optimizer, batch, precision="fp32", scaler=None):
    model.train()
    group = [batch] if isinstance(batch, torch.Tensor) else batch
    targets = sum(b.size(0) * (b.size(1) - 1) for b in group)
    amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    for attempt in range(9):
        optimizer.zero_grad(set_to_none=True)
        loss = 0
        for micro in group:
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="500m")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--precision", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    parser.add_argument("--steps", type=int, help="Total steps (default 1, inferred for shards)")
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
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
    parser.add_argument("--save-every", type=int, help="Save every N updates (default 100, per shard with --data-dir)")
    parser.add_argument("--mirror", help="Copy to a file, onedrive:path.ckpt or s3://bucket/key.ckpt")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--resume", help="Explicit checkpoint file or completed directory")
    source.add_argument("--fresh", "-fresh", action="store_true", help="Ignore existing checkpoints")
    parser.add_argument("--stop-after", type=int, help="Pause at this absolute step and save")
    parser.add_argument("--inspect", action="store_true", help="count parameters only")
    parser.add_argument("--metrics", choices=["basic", "off"], default="basic")
    add_cost_options(parser)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--metrics-dir", type=Path, help="Override metrics output directory")
    args = parser.parse_args()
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
    if args.data_dir:
        if (args.tokens or args.steps is not None or args.save_every is not None or
                args.checkpoint or args.mirror or args.stop_after is not None):
            parser.error("--data-dir uses local history and one pass with a save after each shard. "
                         "Omit --tokens, --steps, --save-every, --stop-after, --checkpoint and --mirror")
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
        args.scheduler = args.scheduler or "constant"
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
    if args.resume:
        state = read_checkpoint(args.resume, settings, verified=verified)
        start_step = state["step"]
        if manifest:
            completed = state["dataset_state"]["last_completed_shard"]
            if completed * per_shard != start_step:
                raise ValueError("Inconsistent checkpoint shard progress")
        print(f"Resuming {args.resume} after step {start_step}", flush=True)
        if start_step >= args.steps:
            print("Run already complete")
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
    scheduler = make_scheduler(optimizer, args.steps, args.warmup_steps,
                               args.min_lr, args.scheduler)
    if args.resume:
        restore_training(state, optimizer, scheduler, scaler)
        del state
    end_step = args.stop_after or args.steps
    if manifest:
        batches = shard_batches(args.data_dir, manifest, completed, args.seq_len,
                                args.batch_size, vocab)
    directory = args.metrics_dir or (args.storage_root / "metrics" if args.storage_root
                                     else Path("metrics") / run)
    tokenizer = load_tokenizer(args.offline, settings.get("tokenizer_hash")) if args.sample_every else None
    consumed = (completed * manifest["shard_size"] if manifest else
                start_step * args.batch_size * args.seq_len * args.grad_accum_steps)
    with TrainingMetrics(directory if args.metrics == "basic" else None, args.log_every,
                         device, start_step, consumed, args.preset, args.optimizer) as metrics:
        metrics.info["precision"] = precision
        metrics.info["grad_accum_steps"] = args.grad_accum_steps
        if args.metrics == "basic":
            hw = hardware(device, precision, args.peak_tflops)
            metrics.info.update(hw, total_parameters=count, active_matmul_parameters=compute.active,
                                sequence_length=args.seq_len, batch_size=args.batch_size,
                                gpu_cost_per_hour=args.gpu_cost_per_hour)
            print(f"Compute: {compute.active:,} active matmul parameters | "
                  f"{hw['gpu_name'] or 'CPU'} | peak TFLOPS: {hw['peak_tflops'] or 'unknown'}",
                  flush=True)
        micro_step = completed * micro_per_shard if manifest else start_step * args.grad_accum_steps
        def log_result(kind, result):
            directory.mkdir(parents=True, exist_ok=True)
            with (directory / f"{kind}-{metrics.info['session']}.jsonl").open("a", encoding="utf8") as out:
                print(json.dumps(dict(step=step, **result)), file=out)
            print(f"{kind} step={step} {json.dumps(result)}", flush=True)

        for step in range(start_step + 1, end_step + 1):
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
                group.append(batch.to(device))
                if manifest and last:
                    break
            lr = optimizer.param_groups[0]["lr"]
            loss, norm = train_step(model, optimizer, group[0] if len(group) == 1 else group, precision, scaler)
            scheduler.step()
            micro_step += len(group)
            metrics.info["micro_step"] = micro_step
            boundary = last if manifest else (step == end_step or step % args.save_every == 0)
            evaluate = args.eval_every and (step % args.eval_every == 0 or step == end_step)
            sample = args.sample_every and (step % args.sample_every == 0 or step == end_step)
            metrics.record(step, loss, norm, lr, sum(b.size(0)*(b.size(1)-1) for b in group),
                           number if manifest else None, bool(boundary or evaluate or sample),
                           flops=compute.group_flops(group) if args.metrics == "basic" else 0)
            if manifest:
                if last:
                    progress = dict(dataset_id=manifest["id"], last_completed_shard=number,
                                    next_shard=number + 1, global_step=step)
                    manager.save(model, optimizer, scheduler, step, settings, progress, scaler=scaler)
            elif boundary:
                if args.checkpoint:
                    save_checkpoint(args.checkpoint, args.mirror, model, optimizer,
                                    scheduler, step, settings, scaler=scaler)
                else:
                    manager.save(model, optimizer, scheduler, step, settings, scaler=scaler)
            if evaluate:
                log_result("validation", validate(model, validation, args.seq_len, args.batch_size,
                                                  args.eval_batches, precision))
            if sample:
                for prompt in args.sample_prompt or ["The solar system consists of", "Water is important because"]:
                    text = generate(model, tokenizer, prompt, max_new_tokens=args.max_new_tokens,
                                    greedy=True, precision=precision)
                    log_result("samples", dict(prompt=prompt, text=text))


if __name__ == "__main__":
    main()
