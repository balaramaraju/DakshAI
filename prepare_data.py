"""Pack Hugging Face FineWeb-Edu sample-10BT documents into Llama 3 token IDs."""
import argparse
import hashlib
import json
from uuid import uuid4
from pathlib import Path

import torch
from checkpoint import atomic_write, digest

TOKENIZER = "meta-llama/Llama-3.2-1B"
DATASET = "HuggingFaceFW/fineweb-edu"


def documents(offline, revision=None, skip=0):
    if offline:
        import pyarrow.parquet as pq
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(DATASET, repo_type="dataset", revision=revision,
                                      local_files_only=True))
        shards = sorted((root / "sample" / "10BT").glob("*.parquet"))
        if not shards:
            raise FileNotFoundError("No cached FineWeb-Edu sample/10BT shards")
        for shard in shards:
            with pq.ParquetFile(shard) as reader:
                if skip >= reader.metadata.num_rows:
                    skip -= reader.metadata.num_rows
                    continue
                for batch in reader.iter_batches(batch_size=32, columns=["text"]):
                    offset = min(skip, batch.num_rows)
                    skip -= offset
                    yield from batch.column(0).slice(offset).to_pylist()
    else:
        from datasets import load_dataset

        stream = load_dataset(DATASET, "sample-10BT", split="train", streaming=True,
                              revision=revision)
        for row in stream.select_columns(["text"]).skip(skip):
            yield row["text"]


def pack_cursor(texts, tokenizer, limit, document=0, offset=0):
    bos = tokenizer.token_to_id("<|begin_of_text|>")
    eos = tokenizer.token_to_id("<|end_of_text|>")
    if tokenizer.get_vocab_size() != 128256 or (bos, eos) != (128000, 128001):
        raise ValueError("Expected Llama 3 vocabulary and document boundaries")
    result = torch.empty(limit, dtype=torch.long)
    pos = 0
    for index, text in enumerate(texts, start=document):
        if not text or not text.strip():
            continue
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        chunk = [bos, *ids, eos][offset:offset + limit - pos]
        result[pos:pos + len(chunk)] = torch.tensor(chunk)
        pos += len(chunk)
        if pos == limit:
            # Reuse the final target as the first input of the next shard.
            return result, index, offset + len(chunk) - 1
        offset = 0
    raise ValueError(f"Only {pos} tokens available, requested {limit}")


def pack(texts, tokenizer, limit):
    return pack_cursor(texts, tokenizer, limit)[0]


def split_documents(source, validation):
    """Preserve raw row indices so the source cursor still works after filtering."""
    for text in source:
        if not text:
            yield None
            continue
        key = hashlib.sha256(text.strip().encode("utf8")).digest()
        held_out = int.from_bytes(key[:8], "big") % 200 == 0
        yield text if held_out == validation else None


def append_shard(root, size, tokenizer, tokenizer_hash, offline, validation_size=None):
    from huggingface_hub import HfApi, snapshot_download

    file = root / "dataset_state.json"
    spec = dict(dataset=DATASET, subset="sample-10BT", tokenizer=TOKENIZER,
                tokenizer_hash=tokenizer_hash, shard_size=size, offline=offline)
    if file.exists():
        state = json.loads(file.read_text(encoding="utf8"))
        if any(state[k] != v for k, v in spec.items()):
            raise ValueError("Keep the same shard size, tokenizer and offline mode or use a new folder")
    else:
        revision = (Path(snapshot_download(DATASET, repo_type="dataset", local_files_only=True)).name
                    if offline else HfApi().dataset_info(DATASET).sha)
        state = dict(**spec, revision=revision, id=uuid4().hex, document=0, offset=0, files=[])
        if validation_size:
            held = split_documents(documents(offline, revision), True)
            val = pack(held, tokenizer, validation_size + 1)
            val_path = root / "validation.pt"
            if val_path.exists():
                raise FileExistsError(f"Use a new data folder or restore the manifest for {val_path}")
            atomic_write(val_path, lambda tmp: torch.save(val, tmp))
            state["validation"] = dict(size=validation_size, sha256=digest(val_path),
                                       split="sha256-1-in-200-v1")
    if validation_size and state.get("validation", {}).get("size") != validation_size:
        raise ValueError("Validation split is fixed at creation. Use a new root for a new split.")
    number = len(state["files"]) + 1
    path = root / f"shard_{number:05d}.pt"
    if path.exists():
        raise FileExistsError(f"Unlisted shard {path}. Move it aside before retrying.")
    source = documents(offline, state["revision"], state["document"])
    if "validation" in state:
        source = split_documents(source, False)
    tokens, doc, offset = pack_cursor(source, tokenizer, size + 1,
                                      state["document"], state["offset"])
    atomic_write(path, lambda tmp: torch.save(tokens, tmp))
    state["files"].append(dict(name=path.name, sha256=digest(path)))
    state.update(document=doc, offset=offset)
    atomic_write(file, lambda tmp: tmp.write_text(json.dumps(state, indent=2), encoding="utf8"))
    print(f"Prepared {path} with {size:,} next-token targets")


def main():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--shard-size", type=int, help="Append one shard with N next-token targets")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--validation-size", type=int, help="Fixed held-out targets for a new shard dataset")
    parser.add_argument("--storage-root", type=Path,
                        help="Prepare shards in ROOT/data on a local or mounted filesystem")
    args = parser.parse_args()
    if args.validation_size is not None and (args.validation_size < 1 or not args.shard_size):
        parser.error("--validation-size requires a positive target count and --shard-size")
    if args.storage_root is not None:
        if args.output_dir or args.shard_size is None:
            parser.error("--storage-root requires --shard-size and replaces --output-dir")
        args.output_dir = args.storage_root / "data"
        print(f"Shard directory: {args.output_dir.resolve()}", flush=True)
    if args.shard_size is not None:
        if args.shard_size < 1 or args.output or args.limit is not None:
            parser.error("Use positive --shard-size without --output or --limit")
    elif args.output_dir:
        parser.error("--output-dir requires --shard-size")
    args.limit = 100000 if args.limit is None else args.limit
    args.output = args.output or Path("fineweb-edu.pt")
    if args.limit < 2:
        parser.error("Need at least two tokens")
    path = hf_hub_download(TOKENIZER, "tokenizer.json", local_files_only=args.offline)
    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_padding()
    tokenizer.no_truncation()
    if args.shard_size:
        append_shard(args.output_dir or Path("data/fineweb-edu"), args.shard_size,
                     tokenizer, digest(Path(path)), args.offline, args.validation_size)
        return
    tokens = pack(documents(args.offline), tokenizer, args.limit)
    with args.output.open("xb") as out:
        torch.save(tokens, out)
    print(f"Saved {tokens.numel():,} tokens to {args.output}")


if __name__ == "__main__":
    main()
