import math
import unittest
from unittest.mock import patch

import torch

from train import PRESETS, build_model, make_optimizer, make_scheduler, train_step, weight_dtype


class TrainingTests(unittest.TestCase):
    def test_t4_precision(self):
        with patch("torch.cuda.is_bf16_supported", return_value=False) as supported:
            self.assertEqual(weight_dtype("cuda", False), torch.float32)
            supported.assert_called_once_with(including_emulation=False)
        with patch("torch.cuda.is_bf16_supported", return_value=True):
            self.assertEqual(weight_dtype("cuda", False), torch.bfloat16)
            self.assertEqual(weight_dtype("cuda", True), torch.float32)

    def test_adamw_warmup_and_decay(self):
        model = build_model(dict(vocab_size=32, width=16, heads=4, kv_heads=2,
                                 num_layers=1, num_experts=3), "cpu", torch.float32)
        opt = make_optimizer(model, "adamw", 0.001, 0.1)
        self.assertIsInstance(opt, torch.optim.AdamW)
        for group in opt.param_groups:
            for p in group["params"]:
                self.assertEqual(group["weight_decay"], 0.1 if p.ndim >= 2 else 0)
        schedule = make_scheduler(opt, 4, 2, 0.0001, "cosine")
        before = model.lm_head.weight.detach().clone()
        for rate in (0.0005, 0.001, 0.00055, 0.0001):
            self.assertAlmostEqual(opt.param_groups[0]["lr"], rate)
            loss, norm = train_step(model, opt, torch.tensor([[1, 2, 3, 4]]))
            self.assertTrue(math.isfinite(norm))
            self.assertTrue(math.isfinite(loss))
            schedule.step()
        self.assertFalse(torch.equal(before, model.lm_head.weight))
        self.assertEqual(opt.state[model.lm_head.weight]["step"].item(), 4)

    def test_scheduler_boundaries(self):
        opt = make_optimizer(torch.nn.Linear(2, 2), "sgd", 0.01, 0)
        for steps, mode in [(1, "cosine"), (3, "constant")]:
            scheduler = make_scheduler(opt, steps, 0, 0.001, mode)
            for _ in range(steps):
                self.assertEqual(opt.param_groups[0]["lr"], 0.01)
                opt.step()
                scheduler.step()
        with self.assertRaises(ValueError):
            make_scheduler(opt, 3, 3, 0, "cosine")

    def test_sizes(self):
        for key, size in [("500m", 497051904), ("1b", 992699392), ("10b", 9980332032)]:
            model = build_model(PRESETS[key], "meta", torch.float32)
            self.assertEqual(sum(p.numel() for p in model.parameters()), size)

    def test_update(self):
        config = dict(vocab_size=32, width=16, heads=4, kv_heads=2,
                      num_layers=2, num_experts=3)
        model = build_model(config, "cpu", torch.bfloat16)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        before = model.lm_head.weight.detach().clone()
        loss, _ = train_step(model, optimizer, torch.tensor([[1, 2, 3, 4]]))
        self.assertTrue(math.isfinite(loss))
        self.assertFalse(torch.equal(before, model.lm_head.weight))
        for block in model.backbone.layers:
            self.assertEqual(block.moe.counts.sum().item(), 0)
