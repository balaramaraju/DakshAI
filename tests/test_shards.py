import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

import torch

import train
from checkpoint import CheckpointManager, digest
from prepare_data import pack_cursor


class ShardTests(unittest.TestCase):
    def test_storage_root(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "mounted volume"
            config = dict(vocab_size=32, width=16, heads=4, kv_heads=2,
                          num_layers=1, num_experts=3)
            argv = ["train.py", "--storage-root", str(root), "--device", "cpu"]
            with patch.dict(train.PRESETS, {"500m": config}), patch.object(sys, "argv", argv):
                with patch("sys.stderr"), self.assertRaises(SystemExit):
                    train.main()
                self.assertFalse(root.exists())
                (root / "data").mkdir(parents=True)
                path = root / "data/shard_00001.pt"
                torch.save(torch.arange(9), path)
                manifest = dict(id="test", shard_size=8, files=[
                    dict(name=path.name, sha256=digest(path))])
                (root / "data/dataset_state.json").write_text(json.dumps(manifest))
                train.main()
                manager = CheckpointManager(root / "checkpoints")
                first = manager.latest()
                log, = (root / "metrics").glob("training-*.jsonl")
                row = json.loads(log.read_text())
                self.assertEqual((row["shard"], row["total_tokens"]), (1, 8))
                self.assertTrue((first.parent / "dataset_state.json").is_file())
                with patch.object(train, "train_step", side_effect=AssertionError):
                    train.main()
                self.assertEqual(manager.latest(), first)

    def test_document_cursor(self):
        tokenizer = Mock()
        tokenizer.get_vocab_size.return_value = 128256
        tokenizer.token_to_id.side_effect = [128000, 128001] * 3
        tokenizer.encode.return_value.ids = [3, 4, 5]
        docs = ["a", "", "b", "c"]
        a, doc, offset = pack_cursor(docs, tokenizer, 7)
        b, _, _ = pack_cursor(docs[doc:], tokenizer, 7, doc, offset)
        expected, _, _ = pack_cursor(docs, tokenizer, 13)
        self.assertEqual(a[-1], b[0])
        self.assertTrue(torch.equal(torch.cat([a, b[1:]]), expected))

    def test_interruption_and_append(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            manifest = dict(id="example", shard_size=9, files=[])
            def append():
                i = len(manifest["files"])
                path = root / f"shard_{i+1:05d}.pt"
                torch.save(torch.arange(10) + 9*i, path)
                manifest["files"].append(dict(name=path.name, sha256=digest(path)))
                (root / "dataset_state.json").write_text(json.dumps(manifest))

            def run(name, *flags):
                config = dict(vocab_size=64, width=16, heads=4, kv_heads=2,
                              num_layers=1, num_experts=3)
                argv = ["train.py", "--data-dir", str(root), "--checkpoint-dir", str(root/name),
                        "--metrics-dir", str(root / name / "metrics"),
                        "--device", "cpu", "--optimizer", "adamw", "--seq-len", "4",
                        "--batch-size", "2", *flags]
                with patch.dict(train.PRESETS, {"500m": config}), patch.object(sys, "argv", argv):
                    train.main()
                return torch.load(CheckpointManager(root/name).latest(), weights_only=True)

            append()
            append()
            full = run("full")
            original = train.train_step
            seen = []
            def record(model, optimizer, batch, *args):
                seen.extend(batch[:, 1:].flatten().tolist())
                if len(seen) == 18:
                    raise InterruptedError
                return original(model, optimizer, batch, *args)

            with patch.object(train, "train_step", record), self.assertRaises(InterruptedError):
                run("partial")
            self.assertEqual(seen, list(range(1, 19)))
            manager = CheckpointManager(root / "partial")
            sidecar = manager.latest().parent / "dataset_state.json"
            self.assertEqual(json.loads(sidecar.read_text())["last_completed_shard"], 1)
            (root / "shard_00001.pt").rename(root / "unavailable.pt")
            seen.clear()
            with patch.object(train, "train_step", record):
                restored = run("partial")
            self.assertEqual(seen, list(range(10, 19)))
            records = [json.loads(line) for path in (root / "partial/metrics").glob("*.jsonl")
                       for line in path.read_text().splitlines()]
            self.assertEqual(sorted(r["total_tokens"] for r in records), [9, 18])
            self.assertEqual(len({r["session"] for r in records}), 2)
            torch.testing.assert_close(full["model"], restored["model"], atol=0, rtol=0)
            append()
            self.assertEqual(run("partial")["dataset_state"]["last_completed_shard"], 3)
            append()
            self.assertEqual(run("partial")["step"], 8)
            self.assertEqual(len(manager.entries()), 3)
