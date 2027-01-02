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


def interactive(model, tokenizer, args):
    print("DakshAI base model. Each question is independent. Answers may be inaccurate.")
    print("Type /complete followed by text for raw completion, or /exit to quit.")
    while True:
        try:
            line = input("\nYou> ").strip()
            if line.lower() in ("/quit", "/exit"):
                break
            if not line:
                continue
            if line == "/complete":
                print("Usage: /complete The solar system consists of")
                continue
            raw = line.startswith("/complete ")
            prompt = line[len("/complete "):] if raw else f"Question: {line}\nAnswer:"
            answer = generate(model, tokenizer, prompt, args.max_new_tokens,
                              args.temperature, args.top_k, args.top_p, args.seed,
                              args.greedy, completion_only=True)
            if not raw:
                answer = answer.partition("\nQuestion:")[0]
            print("DakshAI>", answer.strip() or "[No text generated]")
        except ValueError as error:
            print(f"Cannot generate: {error}")
        except (EOFError, KeyboardInterrupt):
            print()
            break


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--storage-root", type=Path, help="Load latest under ROOT/checkpoints")
    source.add_argument("--checkpoint-dir", type=Path, help="Load latest verified checkpoint in this history")
    source.add_argument("--checkpoint", type=Path, help="Specific completed checkpoint folder or .ckpt file")
    parser.add_argument("--prompt", help="Generate once. Omit for interactive questions.")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=100)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if not (args.max_new_tokens > 0 and args.temperature > 0 and
            args.top_k >= 0 and 0 < args.top_p <= 1):
        parser.error("Invalid generation limits or sampling parameters")
    path = args.checkpoint
    if path is None:
        root = args.checkpoint_dir or args.storage_root / "checkpoints"
        path = CheckpointManager(root).latest()
    if not path:
        parser.error("No completed checkpoints found")
    if not path.exists():
        parser.error(f"Checkpoint does not exist: {path}")
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu or auto.")
    if args.prompt is None:
        print(f"Loading {path} on {device}...", flush=True)
    model, settings = load_model(path, device, verified=args.checkpoint is None)
    tokenizer = load_tokenizer(args.offline, settings.get("tokenizer_hash"))
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    if args.prompt is None:
        return interactive(model, tokenizer, args)
    print(generate(model, tokenizer, args.prompt, args.max_new_tokens, args.temperature,
                   args.top_k, args.top_p, args.seed, args.greedy))


if __name__ == "__main__":
    main()
