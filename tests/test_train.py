import math
import unittest

import torch

from train import PRESETS, build_model, train_step


class TrainingTests(unittest.TestCase):
    def test_sizes(self):
        for key, size in [("500m", 497051904), ("10b", 9980332032)]:
            model = build_model(PRESETS[key], "meta", torch.float32)
            self.assertEqual(sum(p.numel() for p in model.parameters()), size)

    def test_update(self):
        config = dict(vocab_size=32, width=16, heads=4, kv_heads=2,
                      num_layers=2, num_experts=3)
        model = build_model(config, "cpu", torch.bfloat16)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        before = model.lm_head.weight.detach().clone()
        loss = train_step(model, optimizer, torch.tensor([[1, 2, 3, 4]]))
        self.assertTrue(math.isfinite(loss))
        self.assertFalse(torch.equal(before, model.lm_head.weight))
        for block in model.backbone.layers:
            self.assertEqual(block.moe.counts.sum().item(), 0)
