"""Replay fixed token windows through a frozen DakshAI checkpoint and count expert inputs."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import torch

from checkpoint import digest
from generate import load_model


def summarize(windows, top_k, tokens_per_window):
    counts = torch.tensor(windows, dtype=torch.long)
    if not (counts.sum(dim=-1) == tokens_per_window * top_k).all():
        raise ValueError("Incomplete expert assignment counts")
    ratios = counts.double() / counts.double().mean(dim=-1, keepdim=True)
    total = counts.sum(dim=0)
    shares = total.double() / total.sum()
    relative = shares * len(shares)
    # Heuristics for investigation, not model quality thresholds.
    low = (ratios < 0.5).all(dim=0)
    high = (ratios > 1.5).all(dim=0)
    return dict(counts=total.tolist(), assignment_pct=(100 * shares).tolist(),
                cv=relative.std(unbiased=False).item(), min_ratio=relative.min().item(),
                max_ratio=relative.max().item(), window_counts=windows,
                unused=(total == 0).nonzero().flatten().tolist(),
                cold=low.nonzero().flatten().tolist(), hot=high.nonzero().flatten().tolist())


@torch.inference_mode()
def measure(model, tokens, seq_len, batch_size, windows=4, batches=5, precision="fp32"):
    device = next(model.parameters()).device
    per_batch = seq_len * batch_size
    if model.training or tokens.ndim != 1 or len(tokens) != windows * batches * per_batch:
        raise ValueError("Expected an eval model and the exact number of flat input tokens")
    layers = [block.moe for block in model.backbone.layers]
    history = [[] for _ in layers]

    def counter(layer, expert):
        def count_rows(module, inputs):
            history[layer][-1][expert] += inputs[0].shape[0]
        return count_rows

    # Count the actual rows dispatched, including the second choice. No re-routing,
    # training-mode counters, shared expert, optimizer or vocabulary projection.
    with ExitStack() as stack:
        for i, moe in enumerate(layers):
            for j, expert in enumerate(moe.experts):
                stack.callback(expert.register_forward_pre_hook(counter(i, j)).remove)
        dtype = torch.bfloat16 if precision == "bf16" else torch.float16
        with torch.autocast(device.type, dtype=dtype, enabled=precision in ("bf16", "fp16")):
            for window in tokens.split(batches * per_batch):
                for counts, moe in zip(history, layers):
                    counts.append([0] * len(moe.experts))
                for batch in window.split(per_batch):
                    model.hidden_states(batch.reshape(batch_size, seq_len).to(device))
    return [summarize(counts, moe.top_k, batches * per_batch)
            for counts, moe in zip(history, layers)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Completed checkpoint directory")
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--expected-tokens", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    folder = args.checkpoint
    progress = json.loads((folder / "dataset_state.json").read_text())
    manifest = json.loads((args.data_dir / "dataset_state.json").read_text())
    shard = progress["last_completed_shard"]
    if (progress["total_tokens"] != args.expected_tokens or progress["token_offset"]
            or progress["dataset_id"] != manifest["id"] or shard < 1
            or shard * manifest["shard_size"] != args.expected_tokens):
        parser.error("Expected the requested end-of-shard checkpoint and matching manifest")
    entry = manifest["files"][shard - 1]
    if progress["shard_sha256"] != entry["sha256"]:
        parser.error("Checkpoint and shard checksums disagree")
    model, settings = load_model(folder, args.device, expected_progress=progress)
    if settings["dataset_id"] != manifest["id"]:
        parser.error("Model and manifest dataset IDs disagree")
    seq, bs = settings["seq_len"], settings["batch_size"]
    n = 20 * seq * bs
    precision = settings["precision"] if args.device == "cuda" else "fp32"
    size = manifest["shard_size"]
    end = size - size % (seq * bs)
    report = dict(checkpoint=folder.name, step=progress["global_step"], trained=args.expected_tokens,
                  dataset_id=manifest["id"], seq_len=seq, batch_size=bs, precision=precision,
                  tokens_per_sample=n, windows=4, top_k=model.backbone.layers[0].moe.top_k,
                  samples={})
    for name, filename, info, start in [
        ("validation", "validation.pt", manifest["validation"], 0),
        ("training", f"shard_{shard:05d}.pt", entry, end - n),
    ]:
        path = args.data_dir / filename
        if start < 0 or digest(path) != info["sha256"]:
            parser.error(f"Insufficient data or checksum mismatch for {path}")
        ids = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if len(ids) <= start + n:
            parser.error(f"Insufficient targets in {path}")
        rows = measure(model, ids[start:start+n], seq, bs, precision=precision)
        report["samples"][name] = dict(file=filename, start=start, layers=rows)
        print(f"\n{name} | layer (1-based) | CV | min/mean | max/mean | cold / hot experts (0-based)")
        for i, row in enumerate(rows, 1):
            print(f"{i:2d}  {row['cv']:.3f}  {row['min_ratio']:.2f}x  "
                  f"{row['max_ratio']:.2f}x  {row['cold']} / {row['hot']}")
    print("\nSame expert outside 0.5–1.5x in the same direction across both samples:")
    for i, (v, t) in enumerate(zip(report["samples"]["validation"]["layers"],
                                   report["samples"]["training"]["layers"]), 1):
        for direction in ("cold", "hot"):
            for expert in sorted(set(v[direction]) & set(t[direction])):
                print(f"REVIEW layer {i}, expert {expert} ({direction})")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2)
    print(f"Saved per-expert counts and percentages to {args.output}")


if __name__ == "__main__":
    main()
