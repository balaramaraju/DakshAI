"""Generate text using a local or mounted DakshAI checkpoint."""
import argparse
import sys
from pathlib import Path

import torch

from checkpoint import CheckpointManager
from evaluation import generate, load_tokenizer
from model.lm import build_model


def load_model(path, device, verified=False, expected_progress=None):
    if path.is_dir():
        path = CheckpointManager.verify(path)
    elif not verified and path.name == "state.ckpt" and (path.parent / "COMPLETE").exists():
        CheckpointManager.verify(path.parent)
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if expected_progress is not None and state.get("dataset_state") != expected_progress:
        raise ValueError("Checkpoint progress differs from dataset_state.json")
    settings = state["settings"]
    model = build_model(settings["config"], "meta", torch.float32)
    model.load_state_dict(state["model"], assign=True)
    for block in model.backbone.layers:
        block.moe.counts = torch.zeros_like(block.moe.routing_bias, dtype=torch.long)
    if device == "cuda" and not torch.cuda.is_bf16_supported(including_emulation=False):
        model.float()
    return model.to(device).eval(), settings


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--storage-root", type=Path)
    source.add_argument("--checkpoint", type=Path)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    path = args.checkpoint or CheckpointManager(args.storage_root / "checkpoints").latest()
    if not path:
        parser.error("No completed checkpoints found")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model, settings = load_model(path, device, verified=args.storage_root is not None)
    tokenizer = load_tokenizer(args.offline, settings.get("tokenizer_hash"))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    print(generate(model, tokenizer, args.prompt, args.max_new_tokens, args.temperature,
                   args.top_k, args.top_p, args.seed, args.greedy))


if __name__ == "__main__":
    main()
