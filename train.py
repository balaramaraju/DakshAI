"""Next-token training on synthetic data or a flat tensor of token IDs."""
import argparse
import time

import torch
from torch.nn import functional as F

from model.lm import PRESETS, build_model


def train_step(model, optimizer, batch):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = model(batch[:, :-1])
    loss = F.cross_entropy(logits.float().flatten(0, 1), batch[:, 1:].reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True,
                                   foreach=False)
    optimizer.step()
    model.backbone.update_bias()
    return loss.item()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=PRESETS, default="500m")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--tokens", help="torch.save file with 1D long token IDs")
    parser.add_argument("--inspect", action="store_true", help="count parameters only")
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.seq_len) < 1 or args.seq_len > 4096 or args.lr <= 0:
        parser.error("Use positive steps, batch size and lr, with sequence length 1..4096")
    config = PRESETS[args.preset]
    torch.manual_seed(42)
    meta = build_model(config, "meta", torch.float32)
    count = sum(p.numel() for p in meta.parameters())
    print(f"{args.preset}: {count:,} parameters", flush=True)
    if args.inspect:
        return
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("CUDA training requires a BF16-capable CUDA setup")
        if torch.cuda.mem_get_info()[0] < 4 * count:
            parser.error("Insufficient free GPU memory for dense BF16 weights and gradients")
    elif args.preset == "10b" and args.device == "auto":
        parser.error("10b needs a large GPU or explicit --device cpu on a high-memory host")

    vocab = config["vocab_size"]
    data = None
    if args.tokens:
        data = torch.load(args.tokens, map_location="cpu", weights_only=True)
        if not isinstance(data, torch.Tensor) or data.ndim != 1 or data.dtype != torch.long:
            parser.error("Expected a flat torch.long tensor")
        if len(data) <= args.seq_len or data.min() < 0 or data.max() >= vocab:
            parser.error("Check token range and provide at least seq_len + 1 IDs")
    print(f"device={device} BF16 SGD data={args.tokens or 'synthetic'}", flush=True)
    model = build_model(config, device, torch.bfloat16)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr, foreach=False)
    for step in range(1, args.steps + 1):
        start = time.perf_counter()
        if data is None:
            batch = torch.randint(vocab, (args.batch_size, args.seq_len + 1), device=device)
        else:
            starts = torch.randint(len(data) - args.seq_len, (args.batch_size, 1))
            batch = data[starts + torch.arange(args.seq_len + 1)].to(device)
        loss = train_step(model, optimizer, batch)
        print(f"step={step} loss={loss:.4f} seconds={time.perf_counter()-start:.2f}", flush=True)


if __name__ == "__main__":
    main()
