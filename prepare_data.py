"""Pack Hugging Face FineWeb-Edu sample-10BT documents into Llama 3 token IDs."""
import argparse
from pathlib import Path

import torch

TOKENIZER = "meta-llama/Llama-3.2-1B"
DATASET = "HuggingFaceFW/fineweb-edu"


def documents(offline):
    if offline:
        import pyarrow.parquet as pq
        from huggingface_hub import snapshot_download

        root = Path(snapshot_download(DATASET, repo_type="dataset", local_files_only=True))
        shards = sorted((root / "sample" / "10BT").glob("*.parquet"))
        if not shards:
            raise FileNotFoundError("No cached FineWeb-Edu sample/10BT shards")
        for shard in shards:
            with pq.ParquetFile(shard) as reader:
                for batch in reader.iter_batches(batch_size=32, columns=["text"]):
                    yield from batch.column(0).to_pylist()
    else:
        from datasets import load_dataset

        stream = load_dataset(DATASET, "sample-10BT", split="train", streaming=True)
        for row in stream.select_columns(["text"]):
            yield row["text"]


def pack(texts, tokenizer, limit):
    bos = tokenizer.token_to_id("<|begin_of_text|>")
    eos = tokenizer.token_to_id("<|end_of_text|>")
    if tokenizer.get_vocab_size() != 128256 or (bos, eos) != (128000, 128001):
        raise ValueError("Expected Llama 3 vocabulary and document boundaries")
    result = torch.empty(limit, dtype=torch.long)
    pos = 0
    for text in texts:
        if not text or not text.strip():
            continue
        ids = tokenizer.encode(text, add_special_tokens=False).ids
        chunk = [bos, *ids, eos][:limit - pos]
        result[pos:pos + len(chunk)] = torch.tensor(chunk)
        pos += len(chunk)
        if pos == limit:
            return result
    raise ValueError(f"Only {pos} tokens available, requested {limit}")


def main():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--limit", type=int, default=100000)
    parser.add_argument("--output", type=Path, default=Path("fineweb-edu.pt"))
    args = parser.parse_args()
    if args.limit < 2:
        parser.error("Need at least two tokens")
    path = hf_hub_download(TOKENIZER, "tokenizer.json", local_files_only=args.offline)
    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_padding()
    tokenizer.no_truncation()
    tokens = pack(documents(args.offline), tokenizer, args.limit)
    with args.output.open("xb") as out:
        torch.save(tokens, out)
    print(f"Saved {tokens.numel():,} tokens to {args.output}")


if __name__ == "__main__":
    main()
