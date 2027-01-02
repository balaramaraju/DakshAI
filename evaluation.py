"""Held-out next-token evaluation and inference without training side effects."""
from contextlib import contextmanager
import math

import torch
from torch.nn import functional as F


@contextmanager
def evaluating(model, precision):
    training = model.training
    model.eval()
    device = next(model.parameters()).device
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    try:
        with torch.inference_mode(), torch.autocast(
                device.type, dtype=dtype, enabled=precision in ("fp16", "bf16")):
            yield device
    finally:
        model.train(training)


def validate(model, tokens, seq_len, batch_size, max_batches, precision, loss_chunk_size=0):
    with evaluating(model, precision) as device:
        total = torch.zeros((), device=device)
        count = 0
        for _ in range(max_batches):
            remaining = len(tokens) - count - 1
            if remaining <= 0:
                break
            length = min(seq_len, remaining)
            rows = min(batch_size, remaining // length)
            n = rows * length
            batch = tokens[count:count+n+1].unfold(0, length+1, length).to(device)
            labels = batch[:, 1:].reshape(-1)
            if loss_chunk_size:
                hidden = model.hidden_states(batch[:, :-1]).flatten(0, 1)
                for i in range(0, n, loss_chunk_size):
                    rows_slice = slice(i, i + loss_chunk_size)
                    total += F.cross_entropy(model.lm_head(hidden[rows_slice]).float(),
                                             labels[rows_slice], reduction="sum")
                del hidden
            else:
                logits = model(batch[:, :-1])
                total += F.cross_entropy(logits.float().flatten(0, 1), labels, reduction="sum")
                del logits
            count += n
        if not count:
            raise ValueError("Validation needs at least one target")
        loss = total.item() / count
        if not math.isfinite(loss):
            raise FloatingPointError("Non-finite validation loss")
        return dict(loss=loss, perplexity=math.exp(loss), tokens=count)


def load_tokenizer(offline=False, expected_hash=None):
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    from prepare_data import TOKENIZER
    from pathlib import Path
    from checkpoint import digest

    path = hf_hub_download(TOKENIZER, "tokenizer.json", local_files_only=offline)
    if expected_hash and digest(Path(path)) != expected_hash:
        raise ValueError("Tokenizer differs from training data")
    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def generate(model, tokenizer, prompt, max_new_tokens=64, temperature=0.8,
             top_k=50, top_p=0.9, seed=42, greedy=False, precision="fp32",
             completion_only=False):
    if not (max_new_tokens > 0 and temperature > 0 and top_k >= 0 and 0 < top_p <= 1):
        raise ValueError("Invalid generation limits or sampling parameters")
    ids = [tokenizer.token_to_id("<|begin_of_text|>")]
    ids.extend(tokenizer.encode(prompt, add_special_tokens=False).ids)
    start = len(ids) if completion_only else 1
    eos = tokenizer.token_to_id("<|end_of_text|>")
    limit = model.backbone.layers[0].attention.max_seq_len
    if len(ids) + max_new_tokens > limit:
        raise ValueError(f"Prompt and generation must fit in {limit} tokens")
    with evaluating(model, precision) as device:
        rng = torch.Generator(device=device).manual_seed(seed)
        for _ in range(max_new_tokens):
            x = torch.tensor([ids], device=device)
            hidden = model.backbone(model.embedding(x))
            scores = model.lm_head(hidden[0, -1]).float()
            # Llama 3 reserved IDs are not ordinary text. Allow EOS only.
            end_score = scores[eos].clone()
            scores[128000:] = -torch.inf
            scores[eos] = end_score
            if greedy:
                token = scores.argmax().item()
            else:
                values, indices = scores.topk(min(top_k or scores.numel(), scores.numel()))
                probs = (values / temperature).softmax(0)
                probs.masked_fill_(probs.cumsum(0) - probs >= top_p, 0)
                token = indices[torch.multinomial(probs, 1, generator=rng)].item()
            if token == eos:
                break
            ids.append(token)
    return tokenizer.decode(ids[start:], skip_special_tokens=True)
