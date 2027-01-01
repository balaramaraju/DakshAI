import json
from pathlib import Path
import sys
import tempfile
from threading import Event
import unittest
from unittest.mock import patch

import torch

import train
from checkpoint import CheckpointManager, digest


class TokenTrainingTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = self.root / "data"
        self.data.mkdir()
        self.manifest = dict(id="pilot", shard_size=21, files=[])
        self.append()

    def append(self):
        index = len(self.manifest["files"])
        path = self.data / f"shard_{index+1:05d}.pt"
        torch.save(torch.arange(22) + 21*index, path)
        self.manifest["files"].append(dict(name=path.name, sha256=digest(path)))
        (self.data / "dataset_state.json").write_text(json.dumps(self.manifest))

    def job(self, name, *flags):
        config = dict(vocab_size=64, width=16, heads=4, kv_heads=2,
                      num_layers=1, num_experts=3)
        argv = ["train.py", "--data-dir", str(self.data), "--device", "cpu",
                "--checkpoint-dir", str(self.root/name), "--metrics-dir", str(self.root/"metrics"),
                "--seq-len", "4", "--batch-size", "2", "--grad-accum-steps", "2",
                "--optimizer", "adamw", "--total-tokens", "42", "--warmup-tokens", "16", *flags]
        with patch.dict(train.PRESETS, {"500m": config}), patch.object(sys, "argv", argv):
            train.main()

    def read(self, name):
        return torch.load(CheckpointManager(self.root/name).latest(), weights_only=True)

    def test_resume_and_extend(self):
        # Each shard has two updates, 16 targets then a group of 4+1.
        original = train.train_step
        def interrupted(*args):
            if CheckpointManager(self.root/"split").entries():
                raise InterruptedError
            return original(*args)
        with patch.object(train, "train_step", interrupted), self.assertRaises(InterruptedError):
            self.job("split", "--checkpoint-every-tokens", "14")
        progress = self.read("split")["dataset_state"]
        self.assertEqual((progress["last_completed_shard"], progress["token_offset"]), (0, 16))
        self.job("split", "--checkpoint-every-tokens", "14")
        self.append()
        self.job("split", "--checkpoint-every-tokens", "14")
        self.job("full", "--prefetch-batches", "0")
        full, split = self.read("full"), self.read("split")
        for field in ("model", "cpu_rng", "scheduler"):
            torch.testing.assert_close(full[field], split[field], rtol=0, atol=0)
        torch.testing.assert_close(full["optimizer"]["state"], split["optimizer"]["state"], rtol=0, atol=0)
        self.assertEqual(split["scheduler"]["tokens"], 42)
        self.assertEqual(split["step"], 4)
        self.assertAlmostEqual(split["optimizer"]["param_groups"][0]["lr"], 3e-5)
        entries = CheckpointManager(self.root/"split").entries()
        self.assertEqual([json.loads((p/"dataset_state.json").read_text())["total_tokens"]
                          for p in entries], [42, 37, 21])

    def test_benchmark_isolation(self):
        self.job("pilot", "--stop-after", "1")
        before = CheckpointManager(self.root/"pilot").entries()
        with patch.object(CheckpointManager, "latest", side_effect=AssertionError), patch.object(
                CheckpointManager, "save", side_effect=AssertionError):
            self.job("pilot", "--benchmark", "2", "--benchmark-warmup", "1")
        self.assertEqual(before, CheckpointManager(self.root/"pilot").entries())
        report, = (self.root/"metrics/benchmarks").glob("summary-*.json")
        stats = json.loads(report.read_text())
        self.assertEqual((stats["measured_steps"], stats["tokens"]), (1, 5))
        self.assertGreater(stats["tokens_per_sec"], 0)

    def test_default_benchmark(self):
        path = self.data / "shard_00001.pt"
        torch.save(torch.arange(2049) % 64, path)
        self.manifest["shard_size"] = 2048
        self.manifest["files"][0]["sha256"] = digest(path)
        (self.data / "dataset_state.json").write_text(json.dumps(self.manifest))
        self.job("pilot", "--benchmark", "--total-tokens", "2000000000", "--log-every", "100")
        report, = (self.root/"metrics/benchmarks").glob("summary-*.json")
        stats = json.loads(report.read_text())
        self.assertEqual((stats["measured_steps"], stats["tokens"]), (95, 95 * 16))
        self.assertFalse((self.root/"pilot").exists())

    def test_prefetch_refill(self):
        fourth = Event()
        reads = []
        def source():
            for i in range(6):
                reads.append(i)
                if i == 3:
                    fourth.set()
                yield torch.tensor([i]), 1, i == 5

        with train.prefetch_batches(source(), 3) as batches:
            self.assertEqual(next(batches)[0].item(), 0)
            self.assertTrue(fourth.wait(5))
            self.assertEqual(reads, [0, 1, 2, 3])
            self.assertEqual([b.item() for b, _, _ in batches], list(range(1, 6)))

    def test_bad_next_shard(self):
        self.append()
        self.manifest["files"][1]["sha256"] = "bad"
        source = train.shard_batches(self.data, self.manifest, 0, 4, 2, 64, lookahead=True)
        with train.prefetch_batches(source, 3) as batches:
            for _ in range(4):
                self.assertEqual(next(batches)[1], 1)
            with self.assertRaisesRegex(ValueError, "Invalid shard"):
                next(batches)

    def test_schedule(self):
        for pos, expected in [(5, .5), (10, 1.), (55, .55), (100, .1)]:
            self.assertAlmostEqual(train.token_lr(pos, 100, 10, 1., .1, "cosine"), expected)
