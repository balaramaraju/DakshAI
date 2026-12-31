import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from benchmark_precision import summarize

from checkpoint import CheckpointManager, read_checkpoint, restore_training
from train import build_model, make_optimizer, make_scheduler, resolve_precision, train_step


class PrecisionTests(unittest.TestCase):
    def test_benchmark_uses_full_peak_and_excludes_warmup(self):
        rows = [dict(step=i, precision="fp16", tokens=2048, interval_steps=1,
                     loss=11.0, grad_norm=2.0, step_ms=1000 if i <= 5 else 400,
                     cuda_peak_allocated_bytes=(7 if i == 1 else 6) * 2**30)
                for i in range(1, 129)]
        result = summarize(rows, 16, "fp16")
        self.assertEqual(result["tokens_sec"], 5120)
        self.assertTrue(result["throughput_pass"])
        self.assertFalse(result["memory_pass"])
        with self.assertRaises(ValueError):
            summarize(rows[:-1], 16, "fp16")
        rows[0]["loss"] = float("nan")
        with self.assertRaises(ValueError):
            summarize(rows, 16, "fp16")

    def test_selection(self):
        with patch("torch.cuda.is_bf16_supported", return_value=False):
            self.assertEqual(resolve_precision("cuda", "auto"), "fp16")
            self.assertEqual(resolve_precision("cuda", "fp32"), "fp32")
            with self.assertRaises(ValueError):
                resolve_precision("cuda", "bf16")
        with patch("torch.cuda.is_bf16_supported", return_value=True):
            self.assertEqual(resolve_precision("cuda", "auto"), "bf16")
        with self.assertRaises(ValueError):
            resolve_precision("cpu", "fp16")

    def test_scaled_retry_and_resume(self):
        config = dict(vocab_size=32, width=16, heads=4, kv_heads=2,
                      num_layers=1, num_experts=3)
        model = build_model(config, "cpu", torch.float32)
        opt = make_optimizer(model, "sgd", 0.01, 0)
        schedule = make_scheduler(opt, 2, 0, 0.001, "constant")
        scaler = torch.amp.GradScaler("cpu", init_scale=32)
        batch = torch.tensor([[1, 2, 3, 4]])
        hook = model.lm_head.weight.register_hook(lambda g: overflow(g))
        def overflow(g):
            hook.remove()
            return torch.full_like(g, float("inf"))
        with patch.object(opt, "step", wraps=opt.step) as update:
            loss, norm = train_step(model, opt, [batch, batch[:, :2]], "fp16", scaler)
            self.assertEqual(update.call_count, 1)
        self.assertTrue(torch.isfinite(loss) and torch.isfinite(norm))
        self.assertEqual(scaler.get_scale(), 16)
        self.assertEqual(model.backbone.layers[0].moe.counts.sum(), 0)
        settings = dict(device="cpu", precision="fp16")
        with tempfile.TemporaryDirectory() as root:
            history = CheckpointManager(Path(root))
            history.save(model, opt, schedule, 1, settings, scaler=scaler)
            state = read_checkpoint(str(history.latest()), settings)
            restored = torch.amp.GradScaler("cpu")
            restore_training(state, opt, schedule, restored)
            self.assertEqual(scaler.state_dict(), restored.state_dict())
            with self.assertRaisesRegex(ValueError, "precision"):
                read_checkpoint(str(history.latest()), dict(settings, precision="fp32"))
