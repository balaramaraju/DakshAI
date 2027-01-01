import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

import train
from training_metrics import TrainingMetrics


class MetricsTests(unittest.TestCase):
    def test_weighted_means_and_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with TrainingMetrics(root, 2, "cpu", 4, 16, "tiny", "sgd") as metrics:
                for step, n in [(5, 3), (6, 1), (7, 2)]:
                    metrics.begin()
                    metrics.record(step, torch.tensor(float(step)), torch.tensor(1.5),
                                   0.01, n, 2, step == 7)
            path, = root.glob("*.jsonl")
            first, last = map(json.loads, path.read_text().splitlines())
            self.assertAlmostEqual(first["loss"], 5.25)
            self.assertEqual(first["grad_norm"], 1.5)
            self.assertEqual(last["total_tokens"], 22)
            self.assertEqual(last["interval_steps"], 1)
            self.assertGreater(last["tokens_per_sec"], 0)

    def test_off_and_basic_same_weights(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            config = dict(vocab_size=32, width=16, heads=4, kv_heads=2,
                          num_layers=1, num_experts=3)
            results = []
            for mode in ["off", "basic"]:
                path = root / f"{mode}.ckpt"
                argv = ["train.py", "--device", "cpu", "--checkpoint", str(path),
                        "--metrics-dir", str(root / mode), "--metrics", mode,
                        "--steps", "3", "--log-every", "2"]
                with patch.dict(train.PRESETS, {"500m": config}), patch.object(sys, "argv", argv):
                    train.main()
                results.append(torch.load(path, weights_only=True)["model"])
            torch.testing.assert_close(*results, rtol=0, atol=0)
            self.assertFalse((root / "off").exists())
            self.assertTrue((root / "basic").is_dir())
            log, = (root / "basic").glob("*.jsonl")
            row = json.loads(log.read_text().splitlines()[0])
            self.assertGreater(row["achieved_tflops"], 0)
            self.assertEqual(row["interval_flops"], row["tokens"] * row["flops_per_token"])
            self.assertIsNone(row["mfu_percent"])
            self.assertIsNone(row["cost_per_billion_usd"])
