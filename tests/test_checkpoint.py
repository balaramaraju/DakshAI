import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

import train
from checkpoint import CheckpointManager, atomic_write, read_checkpoint


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.tokens = self.root / "tokens.pt"
        torch.save(torch.arange(32), self.tokens)

    def run_job(self, name, *args):
        path = self.root / name
        config = dict(vocab_size=32, width=16, heads=4, kv_heads=2,
                      num_layers=1, num_experts=3)
        history = not name.endswith(".ckpt")
        argv = ["train.py", "--steps", "4", "--optimizer", "adamw", "--device", "cpu",
                "--tokens", str(self.tokens), "--metrics-dir", str(self.root / "metrics"),
                "--checkpoint-dir" if history else "--checkpoint",
                str(path), *args]
        with patch.dict(train.PRESETS, {"500m": config}), patch.object(sys, "argv", argv):
            train.main()
        return torch.load(CheckpointManager(path).latest() if history else path, weights_only=True)

    def test_local_history(self):
        manager = CheckpointManager(self.root / "run")
        self.run_job("run", "--save-every", "1", "--stop-after", "3")
        earlier = manager.latest()
        full = self.run_job("run")
        self.assertEqual(full["step"], 4)
        self.assertEqual(len(manager.entries()), 3)
        self.assertEqual(torch.load(manager.entries()[-1] / "state.ckpt",
                                    weights_only=True)["step"], 2)
        manager.latest().write_bytes(b"truncated")
        with self.assertWarnsRegex(UserWarning, "Skipping invalid"):
            recovered = self.run_job("run")
        self.assertTrue(torch.equal(full["model"]["lm_head.weight"],
                                    recovered["model"]["lm_head.weight"]))
        selected = self.run_job("other", "--resume", str(earlier))
        self.assertEqual(selected["step"], 4)
        fresh = self.run_job("run", "-fresh", "--stop-after", "1")
        self.assertEqual(fresh["step"], 1)
        self.assertEqual(self.run_job("run", "--stop-after", "2")["step"], 2)

    def test_incomplete_ignored_and_corrupt_rejected(self):
        root = self.root / "run"
        (root / "checkpoint-partial-step-9").mkdir(parents=True)
        manager = CheckpointManager(root)
        self.assertIsNone(manager.latest())
        self.run_job("run", "--stop-after", "1")
        manager.latest().write_bytes(b"bad")
        with self.assertWarns(UserWarning), self.assertRaisesRegex(ValueError, "No valid"):
            self.run_job("run")

    def test_resume_matches_continuous(self):
        full = self.run_job("full.ckpt")
        mirror = str(self.root / "mirror.ckpt")
        paused = self.run_job("split.ckpt", "--stop-after", "2", "--mirror", mirror)
        self.assertEqual(paused["step"], 2)
        resumed = self.run_job("split.ckpt", "--resume", mirror)
        def compare(a, b):
            if isinstance(a, torch.Tensor):
                self.assertTrue(torch.equal(a, b))
            elif isinstance(a, dict):
                self.assertEqual(a.keys(), b.keys())
                for key in a:
                    compare(a[key], b[key])
            elif isinstance(a, (tuple, list)):
                self.assertEqual(len(a), len(b))
                for x, y in zip(a, b):
                    compare(x, y)
            else:
                self.assertEqual(a, b)
        compare(full, resumed)
        torch.save(torch.arange(32).flip(0), self.tokens)
        with self.assertRaisesRegex(ValueError, "tokens"):
            self.run_job("split.ckpt", "--resume", mirror)

    def test_failed_write_preserves_previous_step(self):
        path = self.root / "run.ckpt"
        path.write_bytes(b"previous")
        def fail(tmp):
            tmp.write_bytes(b"partial")
            raise OSError("disk full")
        with self.assertRaises(OSError):
            atomic_write(path, fail)
        self.assertEqual(path.read_bytes(), b"previous")

    def test_onedrive_roundtrip(self):
        uri = "onedrive:DakshAI/run 1/latest.ckpt"
        remote = self.root / "remote.ckpt"

        def transfer(command, check):
            self.assertTrue(check)
            self.assertEqual(command[:4], ["rclone", "copyto", "--ignore-times", "--"])
            src, dst = command[-2:]
            if dst == uri:
                remote.write_bytes(Path(src).read_bytes())
            else:
                self.assertEqual(src, uri)
                Path(dst).write_bytes(remote.read_bytes())

        with patch("checkpoint.subprocess.run", side_effect=transfer):
            state = self.run_job("first.ckpt", "--stop-after", "2", "--mirror", uri)
            result = self.run_job("next.ckpt", "--resume", uri)
        self.assertEqual((state["step"], result["step"]), (2, 4))

    def test_remote_failure_and_mock_s3_resume(self):
        uri = "s3://example/run.ckpt"
        with patch("checkpoint.s3_target", side_effect=OSError("offline")):
            with self.assertWarnsRegex(UserWarning, "Mirror failed"):
                state = self.run_job("local.ckpt", "--stop-after", "1", "--mirror", uri)
        self.assertEqual(state["step"], 1)
        with patch("checkpoint.s3_target") as target:
            client = target.return_value = (unittest.mock.Mock(), "example", "run.ckpt")
            client[0].download_file.side_effect = lambda b, k, p: torch.save(state, p)
            restored = read_checkpoint(uri, state["settings"])
            self.assertEqual(restored["step"], 1)
